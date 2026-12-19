"""MH1 stage ABI, Python registry, and render seam (M2 Task 3).

Covers the M2 Task-3 proof obligations:

- the stage ABI header is the single source of the kind/direction/operator-kind
  values and the packed stage code, and the Python mirrors agree with the
  header text (the same pinning discipline ``test_abi_header_equivalence``
  applies to the MH0 RTC text);
- the Python registry does not restate the stage order or the renderable set:
  both come from native, and a Python<->native disagreement is a failure
  rather than a silent divergence;
- every artifact stage emits the ``symmetrix_operator_*`` symbol family plus
  the MH1 descriptor and topology symbols, with the stage's own packed code
  embedded and the descriptor inside the loader's size ceiling;
- the topology a stage records, fingerprints, and embeds is the model's own
  v4 contract projection, never a family literal, so it agrees with the packet
  extents the bundle manifest declares (the M3 loader's identity check);
- rendering is deterministic across processes;
- a stage outside the sequence is refused descriptively, naming the stage
  and the registered families (every sequence-v2 artifact family has a
  landed renderer since M3 Task 4);
- an unrelated MH0 stage render is byte-identical across an MH1 stage render
  in the same process (the Task-1 MH0-isolation rule extended to rendering).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from symmetrix.mh1_pipeline_artifact import (
    _mh1_stage_set_policy,
    mh1_stage_fingerprint,
)
from symmetrix.mh1_pipeline_stages import (
    DEFAULT_STAGE_VARIANTS,
    MH1_STAGE_ABI_VERSION,
    MH1_STAGE_DESCRIPTOR_VERSION,
    MH1_STAGE_DIRECTION_CODES,
    MH1_STAGE_KIND_CODES,
    MH1_STAGE_OPERATOR_KIND,
    STAGE_ABI,
    STAGE_BUILD,
    STAGES,
    StageSpec,
    _stage_symbols,
    artifact_stage_slots,
    generator_closure_sha256,
    get_stage_spec,
    git_provenance,
    _radial_render_payload,
    model_stage_topology,
    render_mh1_pipeline_stage,
    registered_stages,
    renderable_stages,
    renderer_available,
    stage_code,
    stage_family,
    stage_order,
    stage_topology,
)
from symmetrix.mh1_pipeline_topology import (
    LAYER_COUNT,
    MH1_PIPELINE_ABI_TAG,
    MH1_SEQUENCE_VERSION,
    MH1_VARIABLE_PIPELINE_ABI_TAG,
    MH1_VARIABLE_PIPELINE_ABI_VERSION,
    MH1_VARIABLE_SEQUENCE_VERSION,
    mh1_pipeline_artifact_stages,
    mh1_packet_extents,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = TEST_DIRECTORY.parent / "source" / "symmetrix"
ABI_HEADER = PACKAGE_DIRECTORY / "mh1_pipeline_abi.h"

# The sequence declares seventeen artifact slots; the registry registers the
# families whose renderers have landed. Both tables are written out here on
# purpose: this is the assertion side of the single-sourcing test, so an
# expectation must never be derived from the table it checks.
EXPECTED_ARTIFACT_STAGES = (
    "r0_forward",
    "c0_forward",
    "m0_forward",
    "h0_forward",
    "r1_forward",
    "c1_forward",
    "m1_forward",
    "h1_forward",
    "readout",
    "h1_reverse",
    "m1_reverse",
    "c1_reverse",
    "r1_reverse",
    "h0_reverse",
    "m0_reverse",
    "c0_reverse",
    "r0_reverse",
)

# The registered (rendered) families: the r/m/c stage artifacts (M2 Tasks
# 4-5, M3 Task 2), the h node-program artifacts (M3 Task 3), and the
# model-wide readout artifact (M3 Task 4), each with its packed stage code.
EXPECTED_STAGE_CODES = {
    "r0_forward": (1 * LAYER_COUNT + 0) * 2 + 0,
    "c0_forward": (2 * LAYER_COUNT + 0) * 2 + 0,
    "m0_forward": (3 * LAYER_COUNT + 0) * 2 + 0,
    "h0_forward": (4 * LAYER_COUNT + 0) * 2 + 0,
    "r1_forward": (1 * LAYER_COUNT + 1) * 2 + 0,
    "c1_forward": (2 * LAYER_COUNT + 1) * 2 + 0,
    "m1_forward": (3 * LAYER_COUNT + 1) * 2 + 0,
    "h1_forward": (4 * LAYER_COUNT + 1) * 2 + 0,
    "readout": (5 * LAYER_COUNT + 0) * 2 + 0,
    "h1_reverse": (4 * LAYER_COUNT + 1) * 2 + 1,
    "m1_reverse": (3 * LAYER_COUNT + 1) * 2 + 1,
    "c1_reverse": (2 * LAYER_COUNT + 1) * 2 + 1,
    "r1_reverse": (1 * LAYER_COUNT + 1) * 2 + 1,
    "h0_reverse": (4 * LAYER_COUNT + 0) * 2 + 1,
    "m0_reverse": (3 * LAYER_COUNT + 0) * 2 + 1,
    "c0_reverse": (2 * LAYER_COUNT + 0) * 2 + 1,
    "r0_reverse": (1 * LAYER_COUNT + 0) * 2 + 1,
}


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _header_text() -> str:
    return ABI_HEADER.read_text()


@pytest.fixture(scope="module")
def qualified_model():
    """The qualified MH1 model the registry renders against."""

    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1((8, 4, 8, 2, [7, 9]))
    return data


# --------------------------------------------------------------------------
# Stage ABI: header is the source, the Python mirror is pinned to it
# --------------------------------------------------------------------------


def _header_define(name: str) -> str:
    match = re.search(rf"#define {name} ([0-9]+)u", _header_text())
    assert match, f"mh1_pipeline_abi.h must define {name}"
    return match.group(1)


def test_stage_abi_mirrors_pin_the_header_values():
    assert str(MH1_STAGE_ABI_VERSION) == _header_define(
        "SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1"
    )
    assert str(MH1_STAGE_OPERATOR_KIND) == _header_define(
        "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1"
    )
    assert str(MH1_STAGE_DESCRIPTOR_VERSION) == _header_define(
        "SYMMETRIX_MH1_STAGE_DESCRIPTOR_V1"
    )
    assert str(LAYER_COUNT) == _header_define("SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1")


def test_stage_kind_and_direction_codes_pin_the_header():
    for kind, code in MH1_STAGE_KIND_CODES.items():
        assert str(code) == _header_define(
            f"SYMMETRIX_MH1_STAGE_KIND_{kind.upper()}_V1"
        ), kind
    for direction, code in MH1_STAGE_DIRECTION_CODES.items():
        assert str(code) == _header_define(
            f"SYMMETRIX_MH1_STAGE_DIRECTION_{direction.upper()}_V1"
        ), direction


def test_packed_stage_code_matches_the_header_macro():
    """The packing rule has one definition (the header macro) and one
    enforcement point (the runtime cross-check); this pins the Python
    expression to the macro text it claims to implement."""

    text = _header_text()
    match = re.search(
        r"#define SYMMETRIX_MH1_STAGE_CODE_V1\(kind,layer,direction\)(.*?)"
        r"\+ \(uint32_t\)\(direction\)\)",
        text,
        re.DOTALL,
    )
    assert match, "the stage-code macro must keep its documented shape"
    macro = " ".join(match.group(0).split())
    assert "(uint32_t)(kind) * SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1" in macro
    assert "+ (uint32_t)(layer))" in macro
    assert "* 2u)" in macro
    # And the Python implementation agrees with every slot's native code.
    for slot in artifact_stage_slots():
        assert stage_code(slot["kind"], int(slot["layer"]), slot["direction"]) == int(
            slot["stage_code"]
        )


def test_layer_count_is_single_sourced_python_native():
    information = _native()._mh1_pipeline_information()
    assert int(information["layer_count"]) == LAYER_COUNT
    assert int(information["abi_version"]) == MH1_STAGE_ABI_VERSION


@pytest.mark.parametrize("target", ["sm_80", "sm_90", "sm_120"])
def test_stage_target_vocabulary_is_the_abi_pair(target):
    """Every well-formed CUDA target is rendered under its own name.

    The staged target follows the loaded device, so ``sm_80`` and ``sm_90``
    are as admissible as ``sm_120``; only the target constant in the symbol
    stream names the architecture.
    """

    text = _stage_symbols(
        get_stage_spec("r0_forward"),
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="0" * 64,
        topology=stage_topology("r0_forward"),
        target=target,
    )
    assert f'symmetrix_operator_target_v1[] = "{target}"' in text


@pytest.mark.parametrize("target", ["sm_0", "cuda", "sm_bad", "gfx_bad"])
def test_stage_target_vocabulary_refuses_unknown_families(target):
    with pytest.raises(
        ValueError,
        match=r"must be host, sm_<arch>, or gfx<arch>",
    ):
        _stage_symbols(
            get_stage_spec("r0_forward"),
            variant="baseline",
            artifact_id="r0_forward:baseline",
            stage_fingerprint="0" * 64,
            topology=stage_topology("r0_forward"),
            target=target,
        )


class _FakeCudaDevice:
    """A fake evaluator reporting one CUDA runtime environment record."""

    def __init__(self, code, dotted, *, available=True, with_code=True):
        self._record = {"available": available, "compute_capability": dotted}
        if with_code:
            self._record["compute_capability_code"] = code

    def device_cuda_environment(self):
        return dict(self._record)


@pytest.mark.parametrize(
    ("code", "dotted", "target"),
    [(120, "12.0", "sm_120"), (80, "8.0", "sm_80")],
)
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_mh1_stage_set_policy_keys_the_loaded_device_capability(
    code, dotted, target, depth
):
    policy = _mh1_stage_set_policy(
        {"model_type": "MACE_Nonlinear", "interactions": [{} for _ in range(depth)]},
        variants={},
        source_root=None,
        target=target,
        evaluator=_FakeCudaDevice(code, dotted),
    )
    assert policy["target"] == target
    expected_abi = (
        STAGE_ABI
        if depth == 2
        else {
            "tag": MH1_VARIABLE_PIPELINE_ABI_TAG,
            "version": MH1_VARIABLE_PIPELINE_ABI_VERSION,
        }
    )
    assert policy["abi"] == expected_abi
    assert policy["build_base"]["pipeline"] == expected_abi["tag"]
    assert policy["sequence_version"] == (
        MH1_SEQUENCE_VERSION if depth == 2 else MH1_VARIABLE_SEQUENCE_VERSION
    )
    assert policy["compute_capability"] == {
        "available": True,
        "compute_capability": dotted,
        "compute_capability_code": code,
    }


def test_stage_build_identity_carries_the_mh1_pipeline_tag():
    assert STAGE_BUILD["pipeline"] == MH1_PIPELINE_ABI_TAG
    assert STAGE_BUILD["sequence"] == MH1_SEQUENCE_VERSION
    # The MH1 build identity is separate from the MH0 one: no MH1 stage can
    # ever be looked up under an MH0 cache key.
    assert STAGE_BUILD["schema"] == "symmetrix.mh1-stage-build/1"
    assert STAGE_ABI == {
        "tag": MH1_PIPELINE_ABI_TAG,
        "version": 2,
    }


# --------------------------------------------------------------------------
# Registry: order and renderable set come from native, never restated
# --------------------------------------------------------------------------


def test_registry_order_is_the_native_sequence_artifact_order():
    _native()
    assert stage_order() == EXPECTED_ARTIFACT_STAGES
    assert list(stage_order()) == mh1_pipeline_artifact_stages()
    assert [slot["stage"] for slot in artifact_stage_slots()] == list(stage_order())
    # The bundle order is seventeen slots; every artifact family is
    # registered now (the readout landed in M3 Task 4).
    assert registered_stages() == tuple(EXPECTED_STAGE_CODES)
    assert len(registered_stages()) == len(EXPECTED_ARTIFACT_STAGES)


def test_registry_specs_cover_exactly_the_registered_stages():
    assert tuple(STAGES) == registered_stages()
    assert set(DEFAULT_STAGE_VARIANTS) == set(registered_stages())
    for name, spec in STAGES.items():
        assert isinstance(spec, StageSpec)
        assert spec.name == name
        assert spec.kind in (
            "radial",
            "conditioning",
            "message",
            "node_program",
            "readout",
        )
        assert spec.stage_code == EXPECTED_STAGE_CODES[name]
        assert DEFAULT_STAGE_VARIANTS[name] in spec.variants
        assert spec.abi == MH1_PIPELINE_ABI_TAG
        assert spec.abi_version == MH1_STAGE_ABI_VERSION
        assert spec.entry_points and all(
            entry.startswith("symmetrix_mh1_") for entry in spec.entry_points
        )
        assert spec.renderer.startswith("cpp:")
        for relative in spec.generator_closure:
            assert (PACKAGE_DIRECTORY / relative).is_file(), relative
        assert "mh1_pipeline_abi.h" in spec.generator_closure


def test_registry_layer_and_direction_match_the_sequence():
    for name, spec in STAGES.items():
        slot = next(s for s in artifact_stage_slots() if s["stage"] == name)
        assert spec.layer == int(slot["layer"])
        assert spec.direction == slot["direction"]
        assert spec.layer < LAYER_COUNT


def test_registry_renderable_set_is_native_state():
    information = _native()._mh1_stage_renderer_information()
    assert tuple(information["artifact_stages"]) == stage_order()
    assert tuple(information["renderable"]) == renderable_stages()
    # M2 Tasks 4-5 landed the radial and message families, M3 Task 2 the
    # conditioning family, M3 Task 3 the node-program family, and M3 Task 4
    # the model-wide readout, so the renderable set is all seventeen artifact
    # slots in sequence order — the seam's honest state, read from native
    # rather than restated here.
    assert renderable_stages() == tuple(EXPECTED_STAGE_CODES)
    assert len(renderable_stages()) == 17
    for stage in registered_stages():
        assert renderer_available(stage) is True
    for stage in stage_order():
        if stage in registered_stages():
            continue
        assert renderer_available(stage) is False
        assert stage_family(stage) is None
        with pytest.raises(ValueError, match="renderer has not landed"):
            get_stage_spec(stage)
        with pytest.raises(ValueError, match="renderer has not landed"):
            stage_topology(stage)


def test_registry_rejects_stages_outside_the_sequence():
    for name in ("r2_forward", "r0", "e", "R0_FORWARD", "readout_forward"):
        with pytest.raises(ValueError, match="unknown MH1 stage"):
            get_stage_spec(name)
        with pytest.raises(ValueError, match="unknown MH1 stage"):
            renderer_available(name)


def test_registry_generator_closure_exists_and_is_stable():
    digest = generator_closure_sha256()
    assert len(digest) == 64
    assert digest == generator_closure_sha256()


def test_registry_default_variants_are_declared_variants():
    for stage, variant in DEFAULT_STAGE_VARIANTS.items():
        assert variant in get_stage_spec(stage).variants


# --------------------------------------------------------------------------
# Symbol emission: the symmetrix_operator_* family plus MH1 descriptor
# --------------------------------------------------------------------------


def test_stage_symbols_emit_the_operator_family():
    spec = get_stage_spec("r1_reverse")
    text = _stage_symbols(
        spec,
        variant="baseline",
        artifact_id="r1_reverse:baseline",
        stage_fingerprint="a" * 64,
        topology=stage_topology("r1_reverse"),
        target="sm_120",
    )
    # Every symbol the MH0 artifact pattern names, in the MH1 spelling.
    for symbol in (
        "symmetrix_operator_kind_v1",
        "symmetrix_operator_abi_version_v1",
        "symmetrix_operator_scalar_kind_v1",
        "symmetrix_operator_scalar_size_v1",
        "symmetrix_operator_artifact_id_v1",
        "symmetrix_operator_structure_fingerprint_v1",
        "symmetrix_operator_target_v1",
        # The MH1 additions: the packed stage code and the two MH1 tables.
        "symmetrix_operator_stage_code_v1",
        "symmetrix_mh1_stage_descriptor_v1",
        "symmetrix_mh1_stage_topology_v1",
    ):
        assert symbol in text, symbol


def test_stage_symbols_embed_a_parseable_descriptor_and_topology():
    for stage in registered_stages():
        spec = get_stage_spec(stage)
        topology = stage_topology(stage)
        text = _stage_symbols(
            spec,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            stage_fingerprint="b" * 64,
            topology=topology,
            target="sm_120",
        )
        descriptor = re.search(
            r'symmetrix_mh1_stage_descriptor_v1\[\] = (".*?");', text
        )
        assert descriptor, stage
        payload = json.loads(json.loads(descriptor.group(1)))
        assert payload["stage"] == stage
        assert payload["kind"] == spec.kind
        assert payload["layer"] == spec.layer
        assert payload["direction"] == spec.direction
        assert payload["stage_code"] == spec.stage_code
        assert payload["sequence"] == MH1_SEQUENCE_VERSION
        assert payload["abi"] == MH1_PIPELINE_ABI_TAG
        assert payload["version"] == MH1_STAGE_DESCRIPTOR_VERSION
        assert len(json.loads(descriptor.group(1))) < 512
        topology_symbol = re.search(
            r'symmetrix_mh1_stage_topology_v1\[\] = (".*?");', text
        )
        assert topology_symbol, stage
        emitted = json.loads(json.loads(topology_symbol.group(1)))
        assert emitted == json.loads(json.dumps(topology))


def test_stage_symbols_carry_the_packed_code_as_a_constant():
    for stage, code in EXPECTED_STAGE_CODES.items():
        text = _stage_symbols(
            get_stage_spec(stage),
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            stage_fingerprint="c" * 64,
            topology=stage_topology(stage),
            target="sm_120",
        )
        assert f"symmetrix_operator_stage_code_v1 = {code}u;" in text, stage


@pytest.mark.parametrize(
    ("precision", "scalar_kind", "scalar_size"),
    [("float32", "1", "4"), ("float64", "2", "8")],
)
def test_native_stage_symbols_match_the_python_oracle_bytes(
    precision, scalar_kind, scalar_size
):
    """The native emitter and the Python mirror must be one byte stream.

    This is the FP32 byte-identity gate for the symbol half of a rendered
    stage: the historical emission spells the declared scalar width without a
    C++ unsigned suffix, and an FP64 stage declares the same way. A native-only
    ``u`` changes every FP32 rendered stage even when the body and header are
    untouched, so the two emitters are compared verbatim rather than by regex.
    """

    spec = get_stage_spec("r1_reverse")
    topology = stage_topology("r1_reverse")
    artifact_id = "r1_reverse:baseline"
    fingerprint = "f" * 64
    python = _stage_symbols(
        spec,
        variant="baseline",
        artifact_id=artifact_id,
        stage_fingerprint=fingerprint,
        topology=topology,
        target="host",
        precision=precision,
    )
    native = _native()._stage_prepare_symbols(
        {
            "pipeline": "mh1",
            "stage": spec.name,
            "kind": spec.kind,
            "direction": spec.direction,
            "variant": "baseline",
            "artifact_id": artifact_id,
            "stage_fingerprint": fingerprint,
            "target": "host",
            "layout": spec.layout,
            "abi": spec.abi,
            "layer": spec.layer,
            "stage_code": spec.stage_code,
            "abi_version": spec.abi_version,
            "entry_points": list(spec.entry_points),
            "topology": topology,
            "sequence_version": MH1_SEQUENCE_VERSION,
            "precision": precision,
        }
    )
    assert native == python
    assert f"symmetrix_operator_scalar_kind_v1 = {scalar_kind};" in native, precision
    assert f"symmetrix_operator_scalar_size_v1 = {scalar_size};" in native, precision
    assert (
        f"symmetrix_operator_scalar_kind_v1 = {scalar_kind}u;" not in native
    ), precision
    assert (
        f"symmetrix_operator_scalar_size_v1 = {scalar_size}u;" not in native
    ), precision


def test_stage_symbols_use_the_mh1_operator_kind_and_abi():
    text = _stage_symbols(
        get_stage_spec("m0_forward"),
        variant="baseline",
        artifact_id="m0_forward:baseline",
        stage_fingerprint="d" * 64,
        topology=stage_topology("m0_forward"),
        target="sm_120",
    )
    assert "SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1" in text
    assert "SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1" in text
    assert "SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1" not in text


def test_stage_symbols_linkage_follows_the_target():
    device = _stage_symbols(
        get_stage_spec("r0_forward"),
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="e" * 64,
        topology=stage_topology("r0_forward"),
        target="sm_120",
    )
    host = _stage_symbols(
        get_stage_spec("r0_forward"),
        variant="baseline",
        artifact_id="r0_forward:baseline",
        stage_fingerprint="e" * 64,
        topology=stage_topology("r0_forward"),
        target="host",
    )
    assert "__device__ __constant__" in device
    assert "__device__ __constant__" not in host


# --------------------------------------------------------------------------
# Render seam: determinism, topology emission, and clean rejection
# --------------------------------------------------------------------------

_RENDER_SCRIPT = """
import json
import sys
from symmetrix.mh1_pipeline_stages import render_mh1_pipeline_stage
model = json.load(open(sys.argv[1]))
try:
    source = render_mh1_pipeline_stage(
        model, sys.argv[2], variant="baseline",
        artifact_id=sys.argv[2] + ":baseline", target=sys.argv[3])
except ValueError as error:
    sys.stdout.write("REJECT: " + str(error))
else:
    sys.stdout.write(source)
"""


@pytest.fixture(scope="module")
def model_path(tmp_path_factory, qualified_model):
    directory = tmp_path_factory.mktemp("mh1-stage-model")
    path = directory / "qualified.json"
    path.write_text(json.dumps(qualified_model))
    return path


def _render(stage, target, model_path):
    environment = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, str(model_path), stage, target],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(PACKAGE_DIRECTORY.parent.parent),
    )


@pytest.mark.parametrize("target", ["sm_120", "host"])
@pytest.mark.parametrize("stage", sorted(EXPECTED_STAGE_CODES))
def test_render_is_deterministic_across_processes(stage, target, model_path):
    first = _render(stage, target, model_path)
    second = _render(stage, target, model_path)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    # Both families have native bodies: every artifact stage renders a real
    # source whose bytes are process-independent.
    assert "symmetrix_mh1_" + stage in first.stdout
    assert "REJECT" not in first.stdout


@pytest.mark.parametrize(
    "stage", ["c0_forward", "c0_reverse", "c1_forward", "c1_reverse"]
)
def test_c_stage_emits_the_bounded_fast_math_sigmoid(stage, qualified_model):
    """The conditioning SiLU is the finite-bound guard at both directions.

    The `c` stage host artifact compiles under ``-ffast-math``: the unguarded
    ``Scalar(1) / (Scalar(1) + expf(-value))`` becomes an approximate
    reciprocal plus a Newton refinement that evaluates ``0 * inf`` once
    ``expf`` overflows (|value| > ~87), poisoning a dense activation (M5 Task
    9 item C). The emitted guard is a positive comparison over the finite
    bound ``Scalar(1.0e38f)`` -- never a NaN/Inf probe (R-M5.3, M6 Task 0).
    """

    source = render_mh1_pipeline_stage(
        qualified_model,
        stage,
        variant="baseline",
        artifact_id=stage + ":baseline",
        target="host",
    )
    assert "const Scalar sigmoid_exponent = expf(-value);" in source
    assert "const Scalar sigmoid = sigmoid_exponent <= Scalar(1.0e38f)" in source
    assert "? Scalar(1) / (Scalar(1) + sigmoid_exponent) : Scalar(0);" in source
    assert "Scalar(1) / (Scalar(1) + expf(" not in source


def test_non_artifact_slot_rejection_names_the_artifact_vocabulary(model_path):
    # Sequence v2's one non-artifact slot (`e`) has no stage spec at all, so
    # the registry refuses it as unknown while naming the bundle's artifact
    # stages; the native seam refuses it explicitly as an interlude (asserted
    # in-process in test_native_render_refuses_a_non_artifact_slot_as_an_interlude).
    result = _render("e", "sm_120", model_path)
    assert result.returncode == 0, result.stderr
    message = result.stdout.removeprefix("REJECT:")
    assert "'e'" in message
    assert "unknown MH1 stage" in message


def test_render_rejects_stages_outside_the_sequence(qualified_model):
    with pytest.raises(ValueError, match="unknown MH1 stage"):
        render_mh1_pipeline_stage(
            qualified_model,
            "r2_forward",
            variant="baseline",
            artifact_id="r2_forward:baseline",
            target="sm_120",
        )


def test_render_rejects_unknown_variants(qualified_model):
    with pytest.raises(ValueError, match="does not support variant 'fast'"):
        render_mh1_pipeline_stage(
            qualified_model,
            "m1_forward",
            variant="fast",
            artifact_id="m1_forward:fast",
            target="sm_120",
        )


@pytest.mark.parametrize("target", ["sm_0", "cuda", "sm_bad", "gfx_bad"])
def test_render_rejects_bad_targets(qualified_model, target):
    with pytest.raises(
        ValueError,
        match=r"must be host, sm_<arch>, or gfx<arch>",
    ):
        render_mh1_pipeline_stage(
            qualified_model,
            "m1_forward",
            variant="baseline",
            artifact_id="m1_forward:baseline",
            target=target,
        )


@pytest.mark.parametrize("target", ["sm_80", "sm_90", "sm_120"])
def test_render_accepts_every_device_derived_cuda_target(qualified_model, target):
    source = render_mh1_pipeline_stage(
        qualified_model,
        "m1_forward",
        variant="baseline",
        artifact_id="m1_forward:baseline",
        target=target,
    )
    assert f'symmetrix_operator_target_v1[] = "{target}"' in source


def test_native_render_rejects_non_artifact_slots():
    with pytest.raises(ValueError, match="native interlude"):
        _native()._render_mh1_stage_source("e", "baseline", {}, "sm_120")


def test_native_render_requires_the_projected_contract_payload():
    # Both families have bodies now, so the seam's remaining rejection for an
    # artifact stage is a payload that is not the projected contract: the
    # renderer names the missing descriptor instead of emitting a body from
    # nothing.
    with pytest.raises(ValueError, match="'interaction' descriptor"):
        _native()._render_mh1_stage_source("m1_reverse", "baseline", {}, "host")


def test_native_render_refuses_a_non_artifact_slot_as_an_interlude(qualified_model):
    # The Python registry refuses a non-artifact slot first ("unknown MH1
    # stage"), so the executor's interlude wording is asserted at the native
    # seam itself: a slot the sequence runs as an interlude has no renderer.
    payload = _radial_render_payload(qualified_model, 0)
    with pytest.raises(ValueError, match="native interlude"):
        _native()._render_mh1_stage_source("e", "baseline", payload, "sm_120")


def test_stage_topology_is_seeded_from_the_packet_projection():
    # The declared packet axes win over the family defaults, so the descriptor
    # can never disagree with the extents the packet was sized from.
    declared = {
        "identity": MH1_PIPELINE_ABI_TAG,
        "channels": 128,
        "edge_channels": 96,
        "radial": 8,
        "l_max": 3,
    }
    topology = stage_topology("m1_forward", declared)
    assert topology["channels"] == 128
    assert topology["edge_channels"] == 96
    assert topology["radial"] == 8
    assert topology["l_max"] == 3
    assert topology["stage"] == "m1_forward"
    assert topology["layer"] == 1
    assert topology["direction"] == "forward"


def test_stage_topology_rejects_a_foreign_identity():
    with pytest.raises(ValueError, match="does not match the MH1 pipeline identity"):
        stage_topology("r0_forward", {"identity": "symmetrix.foundation-pipeline/4"})


def test_stage_topology_defaults_without_a_declared_projection():
    topology = stage_topology("r0_reverse")
    assert topology["stage"] == "r0_reverse"
    assert topology["layer"] == 0
    assert topology["direction"] == "reverse"
    assert topology["kind"].startswith("mh1_radial")


def _embedded_topology(source):
    symbol = re.search(r'symmetrix_mh1_stage_topology_v1\[\] = (".*?");', source)
    assert symbol
    return json.loads(json.loads(symbol.group(1)))


def _assert_stage_identity_is_the_packet_projection(data):
    """Every stage's recorded/embedded topology equals the packet projection."""

    from symmetrix.mace_nonlinear_execution_contract import (
        make_execution_mh1_v4_contract,
    )

    extents = mh1_packet_extents(make_execution_mh1_v4_contract(data))
    for stage in registered_stages():
        spec = get_stage_spec(stage)
        topology = model_stage_topology(stage, data)
        # Model-wide axes come from the packet top level; width axes are
        # per-layer in the packet, and the stage topology carries its own
        # layer's value (the per-layer loop below covers them).
        for axis in ("layers", "types", "l_max", "radial", "product_tree_species"):
            assert topology[axis] == int(extents[axis]), (stage, axis)
        for axis, value in extents[f"layer_{spec.layer}"].items():
            if axis == "product_tree_weights" and spec.kind != "node_program":
                # The tree arena is a node-program-only axis; other stage
                # families must not declare it in their emitted topology.
                assert axis not in topology, (stage, axis)
                continue
            assert topology[axis] == int(value), (stage, axis)
        # The family fallbacks still claim the qualified C128 width; the
        # emitted identity follows the model instead of the literal.
        assert topology["channels"] != stage_topology(stage)["channels"], stage
        # The fingerprint a bundle records and the source an artifact compiles
        # both carry that same table, which is what the M3 loader's identity
        # check compares against the manifest.
        fingerprint = mh1_stage_fingerprint(
            stage, variant="baseline", model_data=data, target="host"
        )
        assert fingerprint["topology"] == topology, stage
        source = render_mh1_pipeline_stage(
            data,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            stage_fingerprint="f" * 64,
            target="host",
        )
        assert _embedded_topology(source) == topology, stage


def test_stage_identity_topology_is_the_qualified_packet_projection(qualified_model):
    # The Important review finding this pins: the descriptor, the record, and
    # the embedded ``symmetrix_mh1_stage_topology_v1`` symbol said channels=128
    # (the family literal) while the qualified model and the bundle manifest
    # said channels=8.
    _assert_stage_identity_is_the_packet_projection(qualified_model)


def test_stage_identity_topology_follows_a_contract_varied_shape():
    # Same regression on a shape the literals could accidentally match on one
    # axis but not another: 12 node channels and 6 edge channels.
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, varied = _make_generalized_mh1((12, 6, 8, 2, [7]))
    _assert_stage_identity_is_the_packet_projection(varied)


# --------------------------------------------------------------------------
# MH0 isolation: an MH1 stage render leaves MH0 renders byte-identical
# --------------------------------------------------------------------------


def test_mh0_renders_are_byte_identical_across_an_mh1_stage_render(qualified_model):
    """Extends the Task-1 MH0-isolation rule from packet admission to
    rendering: the MH0 stage renderer's bytes do not move because an MH1
    stage render (and its Python-side symbol emission) ran in the same
    process. Asserted against the recorded M1 renderer oracle, so a drift is
    a regression rather than a new baseline."""

    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_cpp_stage_render_r0_readout import ORACLE_SHA256

    # The compact model the recorded oracle digests were captured on.
    from test_foundation_pipeline_stages import _compact_model

    compact = _compact_model()

    def mh0_digest(cell):
        stage, variant, target, _ = cell
        source = _native()._render_stage_source(stage, variant, compact, target)
        return sha256(source.encode()).hexdigest()

    cells = [
        ("r0_forward", "baseline", "host", "c128"),
        ("r0_forward", "baseline", "sm_120", "c128"),
    ]
    before = {cell: mh0_digest(cell) for cell in cells}
    assert before[cells[0]] == ORACLE_SHA256[cells[0]]
    assert before[cells[1]] == ORACLE_SHA256[cells[1]]

    # The MH1 side does work in the same process: symbol emission for every
    # artifact stage plus the native render dispatch (which refuses).
    for stage in registered_stages():
        spec = get_stage_spec(stage)
        _stage_symbols(
            spec,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            stage_fingerprint="f" * 64,
            topology=stage_topology(stage),
            target="sm_120",
        )
        # Both families render real sources here (Tasks 4-5) - the MH0
        # digests must still not move.
        render_mh1_pipeline_stage(
            qualified_model,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            target="sm_120",
        )

    after = {cell: mh0_digest(cell) for cell in cells}
    assert after == before


# --------------------------------------------------------------------------
# Native MH1 stage-set resolution (M7-A Task 3)
# --------------------------------------------------------------------------

import copy  # noqa: E402
from hashlib import sha256 as _sha256  # noqa: E402

from symmetrix import jit  # noqa: E402
from symmetrix.foundation_pipeline_artifact import (  # noqa: E402
    _canonical_fingerprint,
    _model_file_sha256,
    _native_bridge_sha256,
)
from symmetrix.mace_nonlinear_execution_contract import (  # noqa: E402
    make_execution_mh1_v4_contract,
)
from symmetrix.mh1_pipeline_artifact import (  # noqa: E402
    _stage_render_payload,
)
from symmetrix.mh1_pipeline_topology import (  # noqa: E402
    mh1_packet_extents,
)

_DEVICE_TARGET = {
    "available": True,
    "compute_capability": "12.0",
    "compute_capability_code": 120,
}


def _mh1_policy(model_data, *, target, variants=None, precision="float32"):
    """The high-level policy the native MH1 resolver consumes."""

    native_digest = jit.native_source_content_sha256(_native())
    model_sha256 = _canonical_fingerprint(model_data)
    model_file_sha256 = _model_file_sha256(
        None, _canonical_fingerprint({"model_file": model_data})
    )
    policy = {
        "target": target,
        "precision": precision,
        "variants": dict(variants or {}),
        "abi_header_path": str(ABI_HEADER),
        "abi": dict(STAGE_ABI),
        "build_base": {**dict(STAGE_BUILD), "precision": precision},
        "jit_generation_version": _native()._required_jit_generation_version(),
        "sequence_version": MH1_SEQUENCE_VERSION,
        "source_content_sha256": native_digest,
        "native_source_content_sha256": _native_bridge_sha256(None, native_digest),
        "generator_closure_sha256": generator_closure_sha256(),
        "git_provenance": git_provenance(),
        "model_sha256": model_sha256,
        "model_file_sha256": model_file_sha256,
    }
    if target == "host":
        host_policy = jit.resolve_host_jit_policy(jit._compiler_argv(None))
        policy["host_policy"] = dict(host_policy.identity)
        policy["cxx_flags"] = [*host_policy.flags, "-fopenmp"]
    else:
        policy["compute_capability"] = dict(_DEVICE_TARGET)
        policy["runtime_target"] = dict(_DEVICE_TARGET)
        policy["nvrtc_options"] = []
    return policy


@pytest.mark.parametrize("target", ["host", "sm_120"])
def test_native_mh1_projection_matches_the_python_render_payload(
    qualified_model, target
):
    policy = _mh1_policy(qualified_model, target=target)
    resolution = _native()._resolve_mh1_stage_set(qualified_model, policy)
    assert resolution["pipeline"] == "mh1"
    assert resolution["target"] == target
    assert resolution["precision"] == "float32"
    # Declared invariant: the caller parsed the model once and the resolver
    # borrows it; the render count is the seventeen projected artifacts.
    assert resolution["parse_count"] == 1
    assert resolution["render_count"] == 17
    assert [row["stage"] for row in resolution["stages"]] == list(
        EXPECTED_ARTIFACT_STAGES
    )
    assert all("render_payload" not in row for row in resolution["stages"])
    assert resolution["packet_extents"] == mh1_packet_extents(
        make_execution_mh1_v4_contract(qualified_model)
    )

    for row in resolution["stages"]:
        identity = _native()._stage_source_identity(row["source"])
        assert identity["stage_key"] == row["stage_key"], row["stage"]
        assert identity["full_sha256"] == row["full_sha256"], row["stage"]
        assert identity["semantic_size"] == row["semantic_size"], row["stage"]
        assert len(row["stage_fingerprint"]) == 64
        assert (
            _sha256(row["access"].encode("utf-8")).hexdigest() == row["access_sha256"]
        )
        # Every projected payload is pinned by its canonical digest against
        # the Python projection without copying the expanded payload.
        spec = get_stage_spec(row["stage"])
        payload = _stage_render_payload(row["stage"], spec, qualified_model)
        assert row["render_payload_digest"] == _canonical_fingerprint(payload)
        assert ("symmetrix_mh1_" + row["stage"]) in row["source"]


@pytest.fixture(scope="module")
def mixed_edge_model():
    """A released-shaped polar model whose two layers disagree on the width."""

    _mace()
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from polar_mh1_backbone_fixture import (
        build_scalar_final_mixed_edge_mh1_definition,
    )

    return build_scalar_final_mixed_edge_mh1_definition()


def test_native_mh1_resolves_a_variable_width_model(mixed_edge_model):
    """A 512/128 model resolves: each stage carries its own layer's width."""

    policy = _mh1_policy(mixed_edge_model, target="host")
    resolution = _native()._resolve_mh1_stage_set(mixed_edge_model, policy)
    assert resolution["packet_extents"]["layer_0"]["edge_channels"] == 512
    assert resolution["packet_extents"]["layer_1"]["edge_channels"] == 128
    assert resolution["packet_extents"]["edge_channels"] == 512
    assert resolution["render_count"] == 17
    for record in resolution["stages"]:
        layer = record["layer"]
        expected = resolution["packet_extents"][f"layer_{layer}"]["edge_channels"]
        assert record["topology"]["edge_channels"] == expected


def test_native_mh1_projection_refuses_a_declared_width_that_is_not_the_tie(
    mixed_edge_model,
):
    """A layer's declared edge width must be the width its own paths tie at.

    The packet projection cross-checks the derived field against the paths it
    claims to follow. The native projector is the production path, so it must
    fail closed on the same contradiction: the paths are what the rendered
    kernels dereference, and a packet sized from the declared field would give
    the layer an arena no path uses.
    """

    model = copy.deepcopy(mixed_edge_model)
    # The layer's paths still tie at 128; only the declared field disagrees.
    interactions = model["execution_contracts"]["MH1_UVU"]["interactions"]
    assert interactions[1]["dimensions"]["channels"] == 128
    interactions[1]["dimensions"]["channels"] = 129
    policy = _mh1_policy(model, target="host")
    with pytest.raises(
        ValueError, match="tied channel width within each interaction layer"
    ):
        _native()._resolve_mh1_stage_set(model, policy)


def test_native_mh1_projection_refuses_a_nonunit_written_output_mask(qualified_model):
    """The native projector resolves masks at generation time (steering F)."""

    model = copy.deepcopy(qualified_model)
    model["interactions"][0]["linear_res"]["output_mask"]["values"][0] = 0.5
    policy = _mh1_policy(model, target="host")
    with pytest.raises(
        ValueError,
        match=r"interactions\[0\]\.linear_res\.output_mask block 0 element 0",
    ):
        _native()._resolve_mh1_stage_set(model, policy)


def test_native_mh1_resolution_is_deterministic(qualified_model):
    policy = _mh1_policy(qualified_model, target="host")
    first = _native()._resolve_mh1_stage_set(qualified_model, policy)
    second = _native()._resolve_mh1_stage_set(qualified_model, policy)
    assert [row["source"] for row in first["stages"]] == [
        row["source"] for row in second["stages"]
    ]
    assert [row["stage_key"] for row in first["stages"]] == [
        row["stage_key"] for row in second["stages"]
    ]


def _untie_one_interaction_layer(model):
    """Make one layer's tensor-product paths disagree on the channel width."""

    paths = model["execution_contracts"]["MH1_UVU"]["interactions"][0]["paths"]
    paths[0]["input_1"]["multiplicity"] = int(paths[0]["input_1"]["multiplicity"]) * 2


_REJECTIONS = {
    "residual": (
        lambda model: model.update({"first_interaction_residual": True}),
        "residual",
    ),
    "field": (
        lambda model: model.update({"has_field_coupling": True}),
        "field-coupled",
    ),
    "layers": (
        lambda model: model["execution_contracts"]["MH1_UVU"]["interactions"].pop(),
        "one product and readout per interaction",
    ),
    "missing_contract": (
        lambda model: model.pop("execution_contracts"),
        "embedded MH1_UVU",
    ),
    "first_layer_readout": (
        lambda model: model["readouts"][0].update({"class": "NonLinearReadoutBlock"}),
        "linear readout for every layer but the last",
    ),
    "last_layer_readout": (
        lambda model: model["readouts"][-1].update({"class": "LinearReadoutBlock"}),
        "nonlinear readout for the last",
    ),
    # The released polar backbone's readout class is admitted, but it is a
    # different block: declaring it without its square hidden linear is a
    # structural mismatch, not a supported class.
    "bias_readout": (
        lambda model: model["readouts"][-1].update(
            {"class": "NonLinearBiasReadoutBlock"}
        ),
        "missing 'linear_mid'",
    ),
    # A cross-layer width difference is expressible now (the packet carries the
    # width per layer), but a width difference *inside* one layer is not: the
    # layer's tensor-product paths must share one channel count. The wording is
    # the Python packet projection's, mirrored natively at projection time.
    "within_layer_channels": (
        _untie_one_interaction_layer,
        "tied channel width within each interaction layer",
    ),
    "correlation": (
        lambda model: model["products"][0]["symmetric_contractions"]["contractions"][
            0
        ].update({"correlation": 2}),
        "correlation-three",
    ),
    "gate_activation": (
        lambda model: model["interactions"][0]["gate"].update(
            {"gate_activation": "tanh"}
        ),
        "gate_activation must be 'sigmoid'",
    ),
    "variant": (
        lambda model: None,
        "does not support variant 'fast'",
    ),
    # Every CUDA `sm_<arch>` is admitted now; the refusal is for a spelling that
    # names no architecture at all.
    "target": (lambda model: None, "unsupported MH1 stage-set target 'sm_90x'"),
    "profile": (lambda model: None, "has no profile tier"),
}


@pytest.mark.parametrize("case", sorted(_REJECTIONS))
def test_native_mh1_resolution_rejects_unsupported_paths(qualified_model, case):
    mutate, match = _REJECTIONS[case]
    model = copy.deepcopy(qualified_model)
    mutate(model)
    variants = {"r0_forward": "fast"} if case == "variant" else None
    target = "sm_90x" if case == "target" else "host"
    policy = _mh1_policy(model, target=target, variants=variants)
    if case == "profile":
        policy["profile"] = "v3_segmented_fp32"
    with pytest.raises(ValueError, match=match):
        _native()._resolve_mh1_stage_set(model, policy)


def test_native_mh1_resolution_admits_host_float64_with_distinct_identity(
    qualified_model,
):
    """Full FP64 is a Host route: same seventeen slots, distinct artifacts.

    The stage set is precision-parameterized, not renumbered: the ordered
    artifact slots and their stage codes are the FP32 ones, while every
    artifact identity (stage key) differs because the emitted body's scalar
    alias, math spelling, and arena width follow the precision. The FP64
    bodies carry no `f`-suffixed math and no FP32 finite bound.
    """

    fp32 = _mh1_policy(qualified_model, target="host")
    fp64 = _mh1_policy(qualified_model, target="host", precision="float64")
    resolution32 = _native()._resolve_mh1_stage_set(qualified_model, fp32)
    resolution64 = _native()._resolve_mh1_stage_set(qualified_model, fp64)

    assert resolution64["precision"] == "float64"
    assert resolution64["target"] == "host"
    assert resolution64["parse_count"] == 1
    assert resolution64["render_count"] == 17
    stages32 = [row["stage"] for row in resolution32["stages"]]
    stages64 = [row["stage"] for row in resolution64["stages"]]
    assert stages64 == list(EXPECTED_ARTIFACT_STAGES)
    assert stages64 == stages32
    keys32 = [row["stage_key"] for row in resolution32["stages"]]
    keys64 = [row["stage_key"] for row in resolution64["stages"]]
    assert len(set(keys64)) == len(EXPECTED_ARTIFACT_STAGES)
    # No FP32 artifact can satisfy an FP64 request: the identities are
    # disjoint, so the two precisions never alias in the artifact cache.
    assert set(keys32).isdisjoint(keys64)

    for row in resolution64["stages"]:
        source = row["source"]
        assert "using Scalar = double;" in source, row["stage"]
        # The module declares the width the loader compares against the
        # evaluator, and its inlined ABI header widens the model arenas so the
        # double body can read them. The FP32 spelling is gone from this copy.
        assert "symmetrix_operator_scalar_kind_v1 = 2;" in source, row["stage"]
        assert "symmetrix_operator_scalar_size_v1 = 8;" in source, row["stage"]
        assert "const void* node_embedding" in source, row["stage"]
        assert "const float* node_embedding" not in source, row["stage"]
        for token in ("expf(", "sqrtf(", "tanhf(", "1.0e38f"):
            assert token not in source, (row["stage"], token)


def test_single_stage_float64_node_renders_match_bundle(qualified_model):
    """Single node stages and the native bundle embed identical FP64 trees."""

    policy = _mh1_policy(qualified_model, target="host", precision="float64")
    rows = {
        row["stage"]: row
        for row in _native()._resolve_mh1_stage_set(qualified_model, policy)["stages"]
    }
    for stage in ("h0_forward", "h1_forward", "h0_reverse", "h1_reverse"):
        row = rows[stage]
        single = render_mh1_pipeline_stage(
            qualified_model,
            stage,
            variant=row["variant"],
            artifact_id=row["artifact_id"],
            stage_fingerprint=row["stage_fingerprint"],
            target="host",
            precision="float64",
        )
        # Bundle identity adds a compile-policy symbol and trailing metadata;
        # the generated numerical body is the single-stage parity contract.
        marker = f"// MH1 {stage} stage body"
        single_body = single[single.index(marker) :]
        bundle_body = row["source"][row["source"].index(marker) :].split(
            "// SYMMETRIX_STAGE_METADATA_BEGIN", 1
        )[0]
        assert bundle_body.rstrip() == single_body.rstrip(), stage


@pytest.mark.parametrize(
    ("precision", "target", "match"),
    [
        ("float16", "host", "float32 or float64"),
        ("float16", "sm_120", "float32 or float64"),
    ],
)
def test_native_mh1_resolution_rejects_unsupported_precisions(
    qualified_model, precision, target, match
):
    policy = _mh1_policy(qualified_model, target=target, precision=precision)
    with pytest.raises(ValueError, match=match):
        _native()._resolve_mh1_stage_set(qualified_model, policy)


def test_native_mh1_resolution_admits_device_float64_with_distinct_identity(
    qualified_model,
):
    """SM120 FP64 is the same seventeen slots rendered in double.

    The device arm follows the Host arm's rule: the ordered artifact slots and
    their stage codes are the FP32 ones, while every artifact identity differs
    because the emitted body's scalar alias, math spelling, and arena width
    follow the precision. The device spelling is CUDA's unqualified double
    overloads -- ``std::exp`` does not exist under ``__CUDACC_RTC__`` -- so a
    host-spelled FP64 body is refused rather than compiled.
    """

    fp32 = _mh1_policy(qualified_model, target="sm_120")
    fp64 = _mh1_policy(qualified_model, target="sm_120", precision="float64")
    resolution32 = _native()._resolve_mh1_stage_set(qualified_model, fp32)
    resolution64 = _native()._resolve_mh1_stage_set(qualified_model, fp64)

    assert resolution64["precision"] == "float64"
    assert resolution64["target"] == "sm_120"
    assert resolution64["parse_count"] == 1
    assert resolution64["render_count"] == 17
    stages32 = [row["stage"] for row in resolution32["stages"]]
    stages64 = [row["stage"] for row in resolution64["stages"]]
    assert stages64 == list(EXPECTED_ARTIFACT_STAGES)
    assert stages64 == stages32
    keys32 = {row["stage_key"] for row in resolution32["stages"]}
    keys64 = {row["stage_key"] for row in resolution64["stages"]}
    assert len(keys64) == len(EXPECTED_ARTIFACT_STAGES)
    # No FP32 device artifact can satisfy an FP64 request.
    assert keys32.isdisjoint(keys64)

    for row in resolution64["stages"]:
        source = row["source"]
        assert "using Scalar = double;" in source, row["stage"]
        assert "symmetrix_operator_scalar_kind_v1 = 2;" in source, row["stage"]
        assert "symmetrix_operator_scalar_size_v1 = 8;" in source, row["stage"]
        assert "const void* node_embedding" in source, row["stage"]
        assert "const float* node_embedding" not in source, row["stage"]
        for token in ("expf(", "sqrtf(", "tanhf(", "1.0e38f"):
            assert token not in source, (row["stage"], token)
        # NVRTC has no standard library: the std spellings cannot compile.
        for token in ("std::exp(", "std::sqrt(", "std::tanh("):
            assert token not in source, (row["stage"], token)
    # The node-program body's sigmoid is the stage that calls the exponential.
    assert (
        "exp("
        in {row["stage"]: row["source"] for row in resolution64["stages"]}["h0_forward"]
    )


def test_native_mh1_device_float32_sources_keep_the_option_vector(qualified_model):
    """FP32 device sources carry the empty NVRTC option vector.

    The staged renderer's source text is no longer an oracle: the artifact
    identity (below, in the fingerprint tests) is the contract, and a pinned
    digest would only re-record itself on every receiver-owned renderer
    change. What remains executable is the policy vector and the precision
    spelling every rendered stage must carry.
    """

    policy = _mh1_policy(qualified_model, target="sm_120")
    assert policy["nvrtc_options"] == []
    resolution = _native()._resolve_mh1_stage_set(qualified_model, policy)
    for row in resolution["stages"]:
        assert "using Scalar = float;" in row["source"], row["stage"]
        assert "__device__" in row["source"], row["stage"]


def test_stage_fingerprint_separates_precision_without_renumbering(qualified_model):
    """The artifact identity carries the precision; nothing else moves."""

    stage = "r0_forward"
    spec = get_stage_spec(stage)
    variant = spec.variants[0]
    fp32 = mh1_stage_fingerprint(
        stage, variant=variant, model_data=qualified_model, target="host"
    )
    fp64 = mh1_stage_fingerprint(
        stage,
        variant=variant,
        model_data=qualified_model,
        target="host",
        precision="float64",
    )
    assert fp32["payload"]["precision"] == "float32"
    assert fp64["payload"]["precision"] == "float64"
    assert fp32["digest"] != fp64["digest"]
    # The stage's own identity is untouched: only the precision differs.
    without_precision_32 = {
        key: value for key, value in fp32["payload"].items() if key != "precision"
    }
    without_precision_64 = {
        key: value for key, value in fp64["payload"].items() if key != "precision"
    }
    assert without_precision_64 == without_precision_32
    with pytest.raises(ValueError, match="float32 or float64"):
        mh1_stage_fingerprint(
            stage,
            variant=variant,
            model_data=qualified_model,
            target="host",
            precision="float16",
        )


def test_float64_policy_drops_fast_math(qualified_model):
    """Both FP64 routes compile strict IEEE; the FP32 routes are unchanged."""

    fp32 = _mh1_stage_set_policy(
        qualified_model,
        variants={},
        source_root=None,
        target="host",
        evaluator=None,
    )
    fp64 = _mh1_stage_set_policy(
        qualified_model,
        variants={},
        source_root=None,
        target="host",
        evaluator=None,
        precision="float64",
    )
    assert fp32["precision"] == "float32"
    assert fp32["build_base"]["precision"] == "float32"
    assert fp64["precision"] == "float64"
    assert fp64["build_base"]["precision"] == "float64"
    flags = list(fp64["cxx_flags"])
    assert "-ffast-math" not in flags
    assert "-Ofast" not in flags
    assert "-fno-fast-math" in flags
    assert "-ffp-contract=off" in flags
    # The compiled-artifact cache key records the same strict identity.
    assert flags[-1] == "-fopenmp"
    assert fp64["host_policy"]["flags"] == flags[:-1]

    class _Device:
        @staticmethod
        def device_cuda_environment():
            return {
                "available": True,
                "compute_capability": "12.0",
                "compute_capability_code": 120,
            }

    # The SM120 FP64 policy carries the strict NVRTC vector the compile
    # records; the FP32 vector stays empty (its cache identity is pinned).
    device64 = _mh1_stage_set_policy(
        qualified_model,
        variants={},
        source_root=None,
        target="sm_120",
        evaluator=_Device(),
        precision="float64",
    )
    device32 = _mh1_stage_set_policy(
        qualified_model,
        variants={},
        source_root=None,
        target="sm_120",
        evaluator=_Device(),
    )
    assert device32["nvrtc_options"] == []
    assert device64["nvrtc_options"] == [
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--ftz=false",
    ]


def test_float64_python_walk_is_refused_by_name(qualified_model):
    """The Python reference walk is float32-only; FP64 refuses by name.

    ``prepare_walk`` builds double tables for the evaluator-native pipeline,
    but ``walk_forward``/``walk_reverse`` mirror float32 ctypes ABI structs.
    Handing them an FP64 preparation must raise the named error instead of
    letting the launches read a half-width arena. The FP32 preparation, which
    is the harness's supported domain, stays accepted.
    """

    from symmetrix.mh1_pipeline_walk import (
        Mh1PythonWalkPrecisionError,
        prepare_walk,
        walk_forward,
        walk_reverse,
    )

    float64 = prepare_walk(qualified_model, precision="float64")
    assert float64.precision == "float64"
    with pytest.raises(Mh1PythonWalkPrecisionError, match="float64"):
        walk_forward({}, qualified_model, {}, {}, preparation=float64)
    with pytest.raises(Mh1PythonWalkPrecisionError, match="float64"):
        walk_reverse({}, qualified_model, {}, {}, preparation=float64)

    float32 = prepare_walk(qualified_model)
    assert float32.precision == "float32"
    # The guard is precision-specific: the FP32 preparation passes it (the
    # empty graph then fails validation on its first field, never precision).
    with pytest.raises(KeyError, match="nodes"):
        walk_forward({}, qualified_model, {}, {}, preparation=float32)


def test_native_mh1_resolution_admits_d3_with_backbone_only_stage_identity(
    qualified_model,
):
    policy = _mh1_policy(qualified_model, target="host")
    corrected_model = copy.deepcopy(qualified_model)
    corrected_model["d3"] = {"enabled": True}

    baseline = _native()._resolve_mh1_stage_set(qualified_model, policy)
    corrected = _native()._resolve_mh1_stage_set(corrected_model, policy)
    baseline_rows = {row["stage"]: row for row in baseline["stages"]}
    corrected_rows = {row["stage"]: row for row in corrected["stages"]}
    assert corrected_rows.keys() == baseline_rows.keys()
    for stage, baseline_row in baseline_rows.items():
        assert corrected_rows[stage]["stage_key"] == baseline_row["stage_key"], stage


def test_native_mh1_topology_requires_every_packet_axis(qualified_model):
    policy = _mh1_policy(qualified_model, target="host")
    resolution = _native()._resolve_mh1_stage_set(qualified_model, policy)
    packet = dict(resolution["packet_extents"])
    topology = _native()._mh1_stage_projection_topology("r0_forward", packet)
    # The width axes live per layer in the packet, so a stage carries its own
    # layer's value; the packet-global pair only sizes the arenas.
    assert topology["channels"] == packet["layer_0"]["channels"]
    assert topology["edge_channels"] == packet["layer_0"]["edge_channels"]
    for axis in (
        "layers",
        "types",
        "channels",
        "l_max",
        "radial",
        "edge_channels",
    ):
        broken = dict(packet)
        broken.pop(axis)
        with pytest.raises(ValueError, match=axis):
            _native()._mh1_stage_projection_topology("r0_forward", broken)
    without_layer = dict(packet)
    without_layer.pop("layer_0")
    with pytest.raises(ValueError, match="layer_0"):
        _native()._mh1_stage_projection_topology("r0_forward", without_layer)


def test_native_mh1_resolution_rejects_a_foundation_model(tmp_path):
    from pathlib import Path as _Path

    source = (
        _Path.home()
        / "tmp"
        / "m7a-source-jit"
        / "task2"
        / "inputs"
        / "mace-mpa-0-medium.json"
    )
    if not source.is_file():
        pytest.skip(f"the real MPA model is absent at {source}")
    assert _sha256(source.read_bytes()).hexdigest() == (
        "75b8943a996eb373ca93ce8394eca8a29605893c6a7847ed7150f0db989e2f43"
    )
    model = json.loads(source.read_text())
    # The real checkpoint is a foundation (MH0) export: the native projection
    # must refuse it by name before deriving any MH1 payload, without a Python
    # pre-projection or fallback. A minimal policy keeps this admission probe
    # free of the model-wide fingerprint costs.
    policy = {"target": "host", "abi_header_path": str(ABI_HEADER)}
    with pytest.raises(ValueError, match="MACE_Nonlinear or MACE_Polar"):
        _native()._resolve_mh1_stage_set(model, policy)
