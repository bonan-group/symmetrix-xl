"""Byte-parity and determinism tests for the C++ M0/M1 stage renderers.

The C++ ``_render_stage_source`` binding is the production stage renderer
since the M1 cutover; the Python M renderers were deleted with it.  The
digests below were recorded at commit 7a4e9f64, where this suite compared
the binding byte-for-byte against the live Python renderer for every cell
of the matrix (Tasks 6-8 proof): identical build request -> identical
source bytes.  They now pin the C++ emission against that recorded oracle.
"""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

import symmetrix

STAGES_TEST = Path(__file__).resolve().parent / "test_foundation_pipeline_stages.py"

_RENDER_SCRIPT = """
import json
import sys
import symmetrix
source = symmetrix._render_stage_source(
    sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4])
sys.stdout.write(source)
"""


def _cpp_render(kind, variant, model_path, target, extra_env=None):
    environment = dict(os.environ, SYMMETRIX_BACKEND="cpu")
    if extra_env:
        environment.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, kind, variant, str(model_path), target],
        capture_output=True,
        text=True,
        env=environment,
    )
    return result


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """The two qualified shapes as on-disk build-request JSON files."""

    directory = tmp_path_factory.mktemp("cpp-render-m-models")
    if str(STAGES_TEST.parent) not in sys.path:
        sys.path.insert(0, str(STAGES_TEST.parent))
    from foundation_stage_test_utils import _pipeline_capture_model
    from test_foundation_pipeline_stages import _compact_model

    compact = directory / "compact-c128.json"
    compact.write_text(json.dumps(_compact_model()))
    second = directory / "second-c96.json"
    second.write_text(json.dumps(_pipeline_capture_model(channels=96)))
    return {"c128": compact, "c96": second}


# stage x variant x target matrix: forward stages are baseline-only; the
# reverse stages run baseline plus their fp32/warp variants on device (the
# host target serves baseline only, exactly like the registry).
CASES = [
    ("m0_forward", "baseline", "sm_120"),
    ("m0_forward", "baseline", "host"),
    ("m0_reverse", "baseline", "sm_120"),
    ("m0_reverse", "fp32_accum", "sm_120"),
    ("m0_reverse", "warp_reduce", "sm_120"),
    ("m0_reverse", "baseline", "host"),
    ("m1_forward", "baseline", "sm_120"),
    ("m1_forward", "baseline", "host"),
    ("m1_reverse", "baseline", "sm_120"),
    ("m1_reverse", "warp_reduce", "sm_120"),
    ("m1_reverse", "warp_reduce_fp32", "sm_120"),
    ("m1_reverse", "baseline", "host"),
]

# SHA-256 of the recorded Python-renderer oracle output per (kind, variant,
# target, shape), captured at commit 7a4e9f64 when the live-oracle cells of
# this suite were green (the binding rendered identical bytes for every
# cell).  Byte-parity with the deleted Python renderer is pinned here.
#
# Re-derivation (after an INTENTIONAL emission change only): check out
# 7a4e9f64 into a scratch worktree (the last commit with the live Python
# renderers), rebuild the extension there, run this suite with
# REGENERATE_ORACLE=1 semantics if present, or replicate each CASES cell by
# calling the deleted renderers (foundation_pipeline_codegen.py /
# _r0_codegen.py / _r1_codegen.py at that commit) on the same payload
# builders, hash the outputs, and update the tables here with the new
# commit recorded above.
# Re-recorded once more for the version-7 tile window (seat T3d, Task 2 pin
# debt): 6fa8df9f bounded the M device row guard and host row loop by
# packet.row_begin/row_count, moving every cell; reverting exactly those
# bound expressions restores each previous digest byte-for-byte.
ORACLE_SHA256 = {
    (
        "m0_forward",
        "baseline",
        "host",
        "c128",
    ): "4c193c799d3bae86ff51dd4636354a8606ea0e231d1537d39e63dedba56f9c27",
    (
        "m0_forward",
        "baseline",
        "host",
        "c96",
    ): "dbd9f8c3ecc810610c3d46492137a33008a0cb3dbc24bd3c39d813885cb5bc6a",
    (
        "m0_forward",
        "baseline",
        "sm_120",
        "c128",
    ): "5714801ed18fec79ca5f04a33b53b5fe6f947c4ca71500ccd10f6eae5822a2bb",
    (
        "m0_forward",
        "baseline",
        "sm_120",
        "c96",
    ): "fee2b8c1cc720beb1a326582086e60a115a426894539d69908fbc637af6dca31",
    (
        "m0_reverse",
        "baseline",
        "host",
        "c128",
    ): "0df6f591aa37b8b4bfed5979250d419fd4f5f9473eb3de9ffa3e2b4c8cfbbe2c",
    (
        "m0_reverse",
        "baseline",
        "host",
        "c96",
    ): "8a3352954fbdb7c49a174f03d8902672b8e08d9487549e01b8ea8a2df71c3120",
    (
        "m0_reverse",
        "baseline",
        "sm_120",
        "c128",
    ): "5d8cdfd35991750ebdf631c68fea1317b6da4fb667428fbd18540b93a14c881f",
    (
        "m0_reverse",
        "baseline",
        "sm_120",
        "c96",
    ): "549db2522abf95864c915deb96304434a834206853792eff82892df6ea3be425",
    (
        "m0_reverse",
        "fp32_accum",
        "sm_120",
        "c128",
    ): "549da84b2df1b7db3575732bd9a9bd1cb1b3cadef11a727002a290cd29576b1c",
    (
        "m0_reverse",
        "fp32_accum",
        "sm_120",
        "c96",
    ): "8bb49d0509ed28e36596e3dc1f26db5e97e47cf8a41a047acbb25b4d795d9a24",
    (
        "m0_reverse",
        "warp_reduce",
        "sm_120",
        "c128",
    ): "3eadd4ef73ce774b2870a6b03739f4e9be352e76da9026e9bc559b238f15527c",
    (
        "m0_reverse",
        "warp_reduce",
        "sm_120",
        "c96",
    ): "665669ae87ecc2724044d97fbd5db855f3c2db96e5e99bd03ee443a0663b4488",
    (
        "m1_forward",
        "baseline",
        "host",
        "c128",
    ): "acf000482a028b5c00cf153ebeb1e1c0aeea2e466aee0ed999453d948c58a638",
    (
        "m1_forward",
        "baseline",
        "host",
        "c96",
    ): "4829dd2689cf6ab7b8c478a92db8c03e1ff3e8d3f0e891407e45af13b39c3a72",
    (
        "m1_forward",
        "baseline",
        "sm_120",
        "c128",
    ): "eebd41139a259057ccd1700a814fca046654b8c2f2b082ce38b2e1faa9db837a",
    (
        "m1_forward",
        "baseline",
        "sm_120",
        "c96",
    ): "a3266a3a41d90a151848bf0939c247ee6c593f2385e80d0506979bf3e2a1904d",
    (
        "m1_reverse",
        "baseline",
        "host",
        "c128",
    ): "dee2324ec808bb3abe2d01ac8a95f17432ca52675dd52e1274c01f0f7df4cf60",
    (
        "m1_reverse",
        "baseline",
        "host",
        "c96",
    ): "8f8a3ac8614f10bdab0d93dd5d45e97e974bfe35e762af37dc7c60179d1fbba4",
    (
        "m1_reverse",
        "baseline",
        "sm_120",
        "c128",
    ): "645fb8fad055c7a3198997a37004fa73c409d79704c8c84e1c02e901bc30b0b9",
    (
        "m1_reverse",
        "baseline",
        "sm_120",
        "c96",
    ): "2c51b8e97996b3f1d486194504f86de9154e41ee5f9a506d687287c433168138",
    (
        "m1_reverse",
        "warp_reduce_fp32",
        "sm_120",
        "c128",
    ): "46b89fc9a03560f640e667546c9744180f9db79b106f7adbb41ff37d3b5350c1",
    (
        "m1_reverse",
        "warp_reduce_fp32",
        "sm_120",
        "c96",
    ): "37dafda2321fb5b321f3d8ab0dde699a3ca064047fa8a9043a5f890c83d7ac14",
    (
        "m1_reverse",
        "warp_reduce",
        "sm_120",
        "c128",
    ): "c5edc2f864bc82a3973fa63c57414bfe895dac2a77a6a91adc44f6d8af0308ca",
    (
        "m1_reverse",
        "warp_reduce",
        "sm_120",
        "c96",
    ): "ea69e1f611a469662c2b5562c969950d63cadf83c5a9db8f939f1cc48f894b90",
}


def _load_model(model_path):
    return json.loads(Path(model_path).read_text())


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(("kind", "variant", "target"), CASES)
def test_cpp_render_matches_the_recorded_python_oracle(
    models, shape, kind, variant, target
):
    """The parity gate: the emission matches the recorded oracle bytes."""

    result = _cpp_render(kind, variant, models[shape], target)
    assert result.returncode == 0, result.stderr
    digest = sha256(result.stdout.encode()).hexdigest()
    expected = ORACLE_SHA256[(kind, variant, target, shape)]
    assert digest == expected, f"{kind}/{variant}/{target}/{shape} render changed"


@pytest.mark.parametrize("shape", ["c128", "c96"])
@pytest.mark.parametrize(("kind", "variant", "target"), CASES)
def test_cpp_render_is_deterministic_across_processes(
    models, shape, kind, variant, target
):
    """Cross-process re-render equality on the C++ side."""
    first = _cpp_render(kind, variant, models[shape], target)
    second = _cpp_render(kind, variant, models[shape], target)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout


def test_cpp_render_pipeline_addressing_matches_recorded_oracle():
    """The shared addressing helper matches the recorded oracle at both targets."""
    for target in ("sm_120", "host"):
        for channels in (None, 96):
            rendered = symmetrix._render_pipeline_addressing(target, channels)
            assert "pipeline_component_offset_v1" in rendered
            suffix = "default" if channels is None else f"c{channels}"
            digest = sha256(rendered.encode()).hexdigest()
            expected = ADDRESSING_ORACLE_SHA256[(target, suffix)]
            assert digest == expected, f"addressing {target}/{suffix} changed"


# Recorded from the Python render_pipeline_addressing oracle at commit
# 7a4e9f64 (byte-identical binding output verified live at recording time).
ADDRESSING_ORACLE_SHA256 = {
    (
        "sm_120",
        "default",
    ): "caed645fd1df75f7b231072e00e64eb7df5e841e56b084fb5b54db1ac9e07905",
    (
        "sm_120",
        "c96",
    ): "63d3e4a84f1947dd76abdffc649700c3d3b12efb3717acce2bd3e8b8c876e879",
    (
        "host",
        "default",
    ): "53082c0cac923398cee9663976679293d4574d2b93a392ca3c5343e1a87c1a3f",
    ("host", "c96"): "262b808068f567728d2f72543353b624418f0c0c1c9d40417b83a2f488c2ad93",
}


def test_cpp_render_topology_follows_the_build_request(models):
    """The 96-channel request renders the padded and warp-aware reductions."""

    padded = _cpp_render("m0_reverse", "fp32_accum", models["c96"], "sm_120")
    assert padded.returncode == 0, padded.stderr
    # fp32 tree staging: float slots padded to 128 with pre-barrier zeros.
    assert "__shared__ float reductions[128];" in padded.stdout
    assert "for (int lane = 96; lane < 128; ++lane)" in padded.stdout
    assert "reductions[lane] = 0.0f;" in padded.stdout
    assert "for (int width = 64; width > 0; width >>= 1)" in padded.stdout

    warp = _cpp_render("m1_reverse", "warp_reduce_fp32", models["c96"], "sm_120")
    assert warp.returncode == 0, warp.stderr
    # Three live warps stage three float slots and a three-term sum.
    assert "__shared__ float reductions[3];" in warp.stdout
    assert (
        "packet.density_dot1[node] = reductions[0] + reductions[1] + reductions[2];"
        in (warp.stdout)
    )

    addressing = symmetrix._render_pipeline_addressing("sm_120", 96)
    assert "l * l * 96" in addressing
    assert ") * 96 + channel;" in addressing


@pytest.mark.parametrize("stage", ["m0_forward", "m0_reverse", "m1_reverse"])
def test_host_m_channel_loop_uses_simd_and_hoisted_offsets(models, stage):
    result = _cpp_render(stage, "baseline", models["c128"], "host")
    assert result.returncode == 0, result.stderr
    source = result.stdout
    channel_loop = "for (int channel = 0; channel < 128; ++channel) {"
    loop_start = source.index(channel_loop)
    assert source[:loop_start].rstrip().endswith("#pragma omp simd")
    assert "pipeline_component_offset_v1" not in source[loop_start:]


def test_cpp_render_rejects_unserviceable_shapes(models, tmp_path):
    """The Python channel guards hold on the C++ side (ValueError parity)."""

    model = _load_model(models["c128"])
    wide = dict(model)
    wide["foundation_pipeline"] = dict(model["foundation_pipeline"], channels=288)
    path = tmp_path / "cpp-render-m-wide.json"
    path.write_text(json.dumps(wide))
    result = _cpp_render("m0_reverse", "baseline", path, "sm_120")
    assert result.returncode != 0
    assert "exceeds the 256-thread stage launch bound" in result.stderr

    wide["foundation_pipeline"] = dict(model["foundation_pipeline"], channels=100)
    path = tmp_path / "cpp-render-m-nonblock.json"
    path.write_text(json.dumps(wide))
    result = _cpp_render("m1_reverse", "warp_reduce_fp32", path, "sm_120")
    assert result.returncode != 0
    assert "must be a multiple of 32" in result.stderr


def test_cpp_render_rejects_unknown_stage_and_variant(models):
    result = _cpp_render("m0_forward", "fp32_accum", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "M forward stages only support the baseline variant" in (result.stderr)

    result = _cpp_render("m0_reverse", "warp_double", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "unknown M variant 'warp_double'" in result.stderr

    result = _cpp_render("m1_reverse", "warp_reduce", models["c128"], "host")
    assert result.returncode != 0
    assert "M host stages only support the baseline variant" in result.stderr

    result = _cpp_render("m2_forward", "baseline", models["c128"], "sm_120")
    assert result.returncode != 0
    assert "unknown stage kind" in result.stderr
