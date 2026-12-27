import json
from pathlib import Path

import pytest
from symmetrix import jit as jit


def test_hip_jit_policy_prefers_hiprtc_and_preserves_hipcc(monkeypatch):
    monkeypatch.setattr(
        jit,
        "jit_hiprtc_information",
        lambda: {"available": True, "library": "libhiprtc.so"},
    )
    assert jit.select_execution_hip_jit_backend("automatic") == "hiprtc"
    assert jit.select_execution_hip_jit_backend("hiprtc") == "hiprtc"
    with pytest.warns(FutureWarning, match="runtime hipcc"):
        assert jit.select_execution_hip_jit_backend("hipcc") == "hipcc"

    monkeypatch.setattr(
        jit,
        "jit_hiprtc_information",
        lambda: {"available": False, "reason": "fixture unavailable"},
    )
    with pytest.raises(jit.JitError, match="no AOT compiler fallback"):
        jit.select_execution_hip_jit_backend("automatic")
    with pytest.raises(jit.JitError, match="explicitly requested"):
        jit.select_execution_hip_jit_backend("hiprtc")
    with pytest.raises(ValueError, match="must be automatic"):
        jit.execution_hip_jit_backend_request("clang")
    monkeypatch.setenv(jit.HIP_JIT_BACKEND_ENVIRONMENT_VARIABLE, "hipcc")
    assert jit.execution_hip_jit_backend_request() == "hipcc"


def test_fake_hiprtc_artifact_is_cached_as_code_object(tmp_path):
    calls = []

    def compile_source(source, options):
        calls.append((source, tuple(options)))
        return b"synthetic gfx1151 code object", "synthetic hipRTC log"

    arguments = {
        "source": 'extern "C" __global__ void kernel() {}\n',
        "abi": {"tag": "symmetrix.jit.hip-module/1", "version": 1},
        "build": {"generator": "hiprtc-test-v1", "contract": "contract-a"},
        "target": {
            "raw_agent_target": "gfx1151",
            "runtime_version": "7.1",
            "native_subgroup_width": 32,
        },
        "cache_root": tmp_path / "cache",
        "hiprtc_information": {
            "available": True,
            "library": "libhiprtc.so",
            "major": 9,
            "minor": 0,
        },
        "compile_source": compile_source,
    }
    built = jit.prepare_hiprtc_jit_artifact(**arguments)
    assert built.status == "built"
    assert built.artifact_path.suffix == ".hsaco"
    manifest = json.loads(Path(built.manifest_path).read_text())
    assert manifest["source"] == "module.hip"
    assert manifest["key_inputs"]["compiler"]["kind"] == "hiprtc"
    assert manifest["key_inputs"]["build"]["backend"] == "hiprtc"
    assert manifest["compiler_options"] == [
        "--std=c++20",
        "-O3",
        "--gpu-architecture=gfx1151",
    ]
    assert len(calls) == 1

    cached = jit.prepare_hiprtc_jit_artifact(**arguments)
    assert cached.status == "cached"
    assert cached.cache_key == built.cache_key
    assert len(calls) == 1


def test_hip_r1_edge_strategy_has_independent_rollback(monkeypatch):
    assert jit.execution_hip_r1_edge_strategy("wave") == "wave"
    assert jit.execution_hip_r1_edge_strategy("serial") == "serial"
    assert jit.execution_hip_r1_edge_strategy(channels=64) == "wave"
    assert jit.execution_hip_r1_edge_strategy(channels=128) == "wave"
    monkeypatch.setenv(jit.HIP_R1_EDGE_STRATEGY_ENVIRONMENT_VARIABLE, "serial")
    assert jit.execution_hip_r1_edge_strategy(channels=64) == "serial"
    with pytest.raises(ValueError, match="must be wave or serial"):
        jit.execution_hip_r1_edge_strategy("automatic")


def test_hip_r1_edge_launch_policy_is_validated_and_tunable(monkeypatch):
    assert jit.execution_hip_r1_edge_launch_policy(channels=128) == {
        "strategy": "wave",
        "edge_threads_per_block": 64,
        "persistent_blocks_per_compute_unit": 8,
    }
    monkeypatch.setenv(jit.HIP_R1_EDGE_THREADS_ENVIRONMENT_VARIABLE, "128")
    monkeypatch.setenv(jit.HIP_R1_EDGE_BLOCKS_PER_CU_ENVIRONMENT_VARIABLE, "4")
    assert jit.execution_hip_r1_edge_launch_policy(channels=128) == {
        "strategy": "wave",
        "edge_threads_per_block": 128,
        "persistent_blocks_per_compute_unit": 4,
    }
    monkeypatch.setenv(jit.HIP_R1_EDGE_THREADS_ENVIRONMENT_VARIABLE, "96")
    with pytest.raises(ValueError, match="power of two"):
        jit.execution_hip_r1_edge_launch_policy(channels=128)


def test_hip_target_identity_preserves_features():
    target = jit.normalize_execution_hip_target_identity(
        {
            "raw_agent_target": "gfx942:xnack-:sramecc+",
            "target_features": "sramecc+:xnack-",
            "compiler_offload_target": "gfx942",
            "runtime_version": "7.1",
            "native_subgroup_width": 64,
        }
    )
    assert target["backend"] == "hip"
    assert target["architecture"] == "gfx942"
    assert target["target_features"] == ["sramecc+", "xnack-"]
    assert target["runtime"]["native_subgroup_width"] == 64


def test_hip_target_rejects_feature_mismatch():
    with pytest.raises(ValueError, match="disagree"):
        jit.normalize_execution_hip_target_identity(
            {"raw_agent_target": "gfx942:xnack+", "target_features": "xnack-"}
        )


def test_cuda_and_hip_cache_keys_do_not_collide():
    common = {
        "source": 'extern "C" int value() { return 1; }',
        "abi": {"tag": "fixture", "version": 1},
        "compiler": {"version": "fixture"},
        "cxx_flags": (),
    }
    cuda = jit.jit_cache_key(
        **common,
        build={"backend": "cuda", "architecture": "sm_90"},
        cpu={"backend": "cuda", "architecture": "sm_90"},
    )
    hip = jit.jit_cache_key(
        **common,
        build={"backend": "hip", "architecture": "gfx942"},
        cpu={"backend": "hip", "architecture": "gfx942"},
    )
    assert cuda != hip


@pytest.mark.parametrize(
    ("version", "target", "expect_dtk"),
    [
        ("HIP version: 7.1.0", "gfx942", False),
        ("HIP version: 6.2.0", "gfx906", False),
        ("dcc version: 26.04.0-0", "gfx906", True),
        ("dcc version: 25.10.0-0", "gfx928", True),
        ("dcc version: 26.04.0-0", "gfx936", True),
    ],
)
def test_fake_hipcc_artifact_records_backend(tmp_path, version, target, expect_dtk):
    compiler = tmp_path / "hipcc"
    compiler.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        f" print({version!r})\n"
        " raise SystemExit(0)\n"
        "pathlib.Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes(b'hip')\n"
    )
    compiler.chmod(0o755)
    result = jit.prepare_execution_hip_jit_artifact(
        'extern "C" int value() { return 1; }',
        abi={"tag": "fixture", "version": 1},
        build={"contract": "same"},
        target=target,
        hipcc=compiler,
        cache_root=tmp_path / "cache",
    )
    assert result.status == "built"
    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest["key_inputs"]["build"]["backend"] == "hip"
    assert manifest["key_inputs"]["cpu"]["architecture"] == target
    assert f"--offload-arch={target}" in manifest["compiler_options"]
    if expect_dtk:
        assert "-DSYMMETRIX_DTK_HIP=1" in manifest["compiler_options"]
    else:
        assert "-DSYMMETRIX_DTK_HIP=1" not in manifest["compiler_options"]
    if target == "gfx928":
        assert "-fsoftfloat-f64" in manifest["compiler_options"]
        assert "-DSYMMETRIX_HIP_SOFTFLOAT_F64=1" in manifest["compiler_options"]
    else:
        assert "-fsoftfloat-f64" not in manifest["compiler_options"]
        assert "-DSYMMETRIX_HIP_SOFTFLOAT_F64=1" not in manifest["compiler_options"]


def test_hip_target_compile_options_centralized():
    assert jit._hip_target_compile_options("gfx942") == ()
    assert jit._hip_target_compile_options("gfx906") == ()
    assert jit._hip_target_compile_options("gfx906", is_dtk=True) == (
        "-DSYMMETRIX_DTK_HIP=1",
    )
    assert jit._hip_target_compile_options("gfx936") == ("-DSYMMETRIX_DTK_HIP=1",)
    assert jit._hip_target_compile_options("gfx928") == (
        "-DSYMMETRIX_DTK_HIP=1",
        "-fsoftfloat-f64",
        "-DSYMMETRIX_HIP_SOFTFLOAT_F64=1",
    )


def test_hsaco_spill_metrics_and_launch_bounds_relaxation():
    import symmetrix

    if not hasattr(symmetrix, "_hsaco_register_spill_metrics") or not hasattr(
        symmetrix, "_relax_hip_launch_bounds"
    ):
        pytest.skip("native hipRTC spill helpers are not built in this environment")

    vgpr_key = b"\xb1.vgpr_spill_count"
    priv_key = b"\xbb.private_segment_fixed_size"

    # Clean zero-spill metadata
    assert symmetrix._hsaco_register_spill_metrics(
        b"\x7fELF" + vgpr_key + b"\x00" + priv_key + b"\x00"
    ) == {"max_vgpr_spill_count": 0, "max_private_segment_bytes": 0}

    # Positive fixint + uint8 (0xcc) + uint16 (0xcd) + uint32 (0xce) across kernels
    blob = (
        b"\x7fELF"
        + vgpr_key
        + b"\x12"
        + priv_key
        + b"\xcc\x80"
        + vgpr_key
        + b"\xcc\xea"  # 234 spills (K100 AI)
        + priv_key
        + b"\xcd\x02\x78"  # 632 bytes (BW)
        + vgpr_key
        + b"\x00"
        + priv_key
        + b"\xce\x00\x00\x04\xb0"  # 1200 bytes
    )
    assert symmetrix._hsaco_register_spill_metrics(blob) == {
        "max_vgpr_spill_count": 234,
        "max_private_segment_bytes": 1200,
    }

    # Truncated buffer must not crash
    assert symmetrix._hsaco_register_spill_metrics(vgpr_key + b"\xcd\x01") == {
        "max_vgpr_spill_count": 0,
        "max_private_segment_bytes": 0,
    }

    # Launch bounds relaxation
    src = (
        "// __launch_bounds__(128, 4)\n"
        'const char* msg = "__launch_bounds__(128, 4)";\n'
        'extern "C" __global__ __launch_bounds__(128, 4)\n'
        "void k1() {}\n"
        'extern "C" __global__ __launch_bounds__((64 * 2), 4, 1)\n'
        "void k2() {}\n"
        'extern "C" __global__ __launch_bounds__(256)\n'
        "void k3() {}\n"
        "void foo__launch_bounds__(128, 4) {}\n"
    )
    relaxed, changed = symmetrix._relax_hip_launch_bounds(src)
    assert changed is True
    assert "// __launch_bounds__(128, 4)\n" in relaxed
    assert 'const char* msg = "__launch_bounds__(128, 4)";\n' in relaxed
    assert 'extern "C" __global__ __launch_bounds__(128)\nvoid k1()' in relaxed
    assert 'extern "C" __global__ __launch_bounds__((64 * 2))\nvoid k2()' in relaxed
    assert 'extern "C" __global__ __launch_bounds__(256)\nvoid k3()' in relaxed
    assert "void foo__launch_bounds__(128, 4) {}" in relaxed

    # Idempotent on already-relaxed source
    relaxed2, changed2 = symmetrix._relax_hip_launch_bounds(relaxed)
    assert changed2 is False
    assert relaxed2 == relaxed


def test_r1_packed_bp8_l1_heuristic_and_env_override(monkeypatch):
    import symmetrix

    if not hasattr(symmetrix, "_should_use_r1_packed_bp8"):
        pytest.skip("native bp8 capability helpers are not built in this environment")

    monkeypatch.delenv("SYMMETRIX_R1_PACKED_BP8", raising=False)

    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx906") == 16384
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx928") == 16384
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx90a") == 16384
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx908") == 16384
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx936") == 32768
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx942") == 32768
    assert symmetrix._hip_isa_l1_data_cache_bytes("gfx_unknown") == 0

    # Small model (64 ch x 10 paths -> 10 KB float4): fits in 16 KB & 32 KB L1
    assert symmetrix._should_use_r1_packed_bp8("gfx906", 64, 10) is False
    assert symmetrix._should_use_r1_packed_bp8("gfx928", 64, 10) is False
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 64, 10) is False

    # Medium model (128 ch x 10 paths -> 20 KB; 128 x 14 -> 28 KB):
    # exceeds 16 KB L1 (Z200 / K100 AI / MI250X) but fits in 32 KB L1 (BW / MI300X)
    assert symmetrix._should_use_r1_packed_bp8("gfx906", 128, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx928", 128, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx90a", 128, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 128, 10) is False
    assert symmetrix._should_use_r1_packed_bp8("gfx942", 128, 14) is False

    # Large model (224 ch x 10 paths -> 35 KB; 224 x 14 -> 49 KB):
    # exceeds both 16 KB and 32 KB L1
    assert symmetrix._should_use_r1_packed_bp8("gfx928", 224, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 224, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx942", 224, 14) is True

    # Unknown target stays conservative unless explicitly overridden
    assert symmetrix._should_use_r1_packed_bp8("gfx_unknown", 224, 14) is False

    # Env overrides: 0 / 1 / auto
    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "0")
    assert symmetrix._should_use_r1_packed_bp8("gfx928", 128, 10) is False
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 224, 14) is False

    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "1")
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 128, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx_unknown", 64, 10) is True

    monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "auto")
    assert symmetrix._should_use_r1_packed_bp8("gfx928", 128, 10) is True
    assert symmetrix._should_use_r1_packed_bp8("gfx936", 128, 10) is False
