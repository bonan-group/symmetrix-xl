from pathlib import Path
import hashlib
import json
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import audit_cuda_release_wheel  # noqa: E402
from tools._symmetrix_build.prebuilt_operator_artifacts import (  # noqa: E402
    plan_foundation_operator_artifacts,
)


def test_cuda_release_audits_before_upload_and_publication():
    workflow = (ROOT / ".github/workflows/release-cuda-wheels.yaml").read_text()
    assert "tools/audit_cuda_release_wheel.py" in workflow
    assert "auditwheel show" in workflow
    assert "manylinux_2_28" in workflow
    assert "install --no-deps" in workflow
    assert "entry_points" in workflow
    assert 'package.glob(f"_native_{selector.replace' in workflow
    assert "_operator_artifacts/catalog.json" in workflow
    assert "sha256sum *.whl" in workflow
    assert "sha256sum -c" in workflow
    assert "name: cuda${{ matrix.cuda_major }}-${{ matrix.target }}-audit" in workflow
    assert "path: wheelhouse/release/*.whl" in workflow
    assert "path: audit" in workflow
    assert "manifest=audit/SHA256SUMS" in workflow
    assert "packages-dir: wheelhouse" in workflow
    assert workflow.index("Audit repaired CUDA wheels") < workflow.index(
        "Upload wheel and audit manifest artifacts"
    )
    assert "self-hosted" not in workflow


def test_cuda_release_keeps_declared_matrix_and_metadata_gate():
    workflow = (ROOT / ".github/workflows/release-cuda-wheels.yaml").read_text()
    for target in ("sm70", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120"):
        assert target in workflow
    assert "uses: ./.github/actions/release-metadata" in workflow
    action = (ROOT / ".github/actions/release-metadata/action.yml").read_text()
    assert "python tools/check_release_metadata.py" in action
    assert "python tools/check_release_metadata.py --require-tag" in action
    assert "publish_pypi" in workflow


def test_release_build_arm_does_not_wire_a_cmake_canonical_json_root():
    for name in ("release-cpu-wheels.yaml", "release-cuda-wheels.yaml"):
        workflow = (ROOT / ".github/workflows" / name).read_text()
        assert "SYMMETRIX_PREBUILT_OPERATOR_CANONICAL_JSON_ROOT" not in workflow
    for name in ("build_cpu_manylinux_wheels.sh", "build_cuda_manylinux_wheels.sh"):
        script = (ROOT / "tools" / name).read_text()
        assert "SYMMETRIX_PREBUILT_OPERATOR_CANONICAL_JSON_ROOT" not in script
        assert "CANONICAL_JSON_ROOT" not in script
    # The canonical model path is an explicit standalone-CLI input after the
    # native build, never a CMake configure key.
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    assert "stage-package" in workflow
    assert '--model "${STAGE_PACKAGE_MODEL}"' in workflow


def test_cpu_release_compatibility_uses_torch_only_in_the_pinned_frontend_step():
    workflow = (ROOT / ".github/workflows/release-cpu-wheels.yaml").read_text()
    assert "Run focused wheel compatibility suite" in workflow
    assert "python -m pytest -q" in workflow
    assert "symmetrix/test/test_polar_end_to_end_fixtures.py" in workflow
    assert "qualify-full" in workflow
    qualify = workflow[
        workflow.index("\n  qualify-full:\n") : workflow.index("\n  publish:\n")
    ]
    torch_free, frontend = qualify.split(
        "- name: Torch-routed frontend against the installed wheel", 1
    )
    build = workflow[workflow.index("\n  build:\n") : workflow.index("\n  test:\n")]
    for lane in (build, torch_free):
        assert "torch==" not in lane
        assert "install torch" not in lane
        assert "install mace-torch" not in lane
    assert (
        "--index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu" in frontend
    )
    assert "python -m pip install mace-torch==0.3.16 e3nn==0.4.4" in frontend
    assert 'SYMMETRIX_TEST_MODEL_DOWNLOADS: "0"' in qualify


def test_backend_release_passes_explicit_source_commit_to_container_build():
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    build_step = workflow[workflow.index("name: Build the x86-64-v4 add-on wheel") :]
    assert "SYMMETRIX_RELEASE_SOURCE_COMMIT: ${{ github.sha }}" in build_step
    assert "python tools/symmetrix_build.py wheel-matrix" in build_step


def test_backend_release_runs_standalone_stage_package_only_after_native_build():
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    build = workflow.index("name: Build the x86-64-v4 add-on wheel")
    stage = workflow.index("name: Build optional standalone stage package")
    repair = workflow.index("name: Repair the wheel to manylinux")
    assert build < stage < repair
    assert "if: ${{ inputs.stage_package_model != '' }}" in workflow
    assert "tools/symmetrix_build.py stage-package" in workflow
    assert '--pipeline "${STAGE_PACKAGE_PIPELINE}"' in workflow
    assert "--build-root /tmp/symmetrix-cpu-addon-build" in workflow


def test_backend_release_accepts_catalog_bound_legacy_descriptor():
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    install_step = workflow[
        workflow.index(
            "name: Install repaired wheel and prove metadata, catalog, and AVX-512 codegen"
        ) :
    ]
    assert 'prebuilt = descriptor.get("prebuilt_operator_artifacts")' in install_step
    assert "if not isinstance(prebuilt, dict):" in install_step
    assert '"target": "host-isa-x86-64-v4"' in install_step
    assert 'item["build_provenance"]["source_content_sha256"]' in install_step
    assert '"sha256:" + descriptor["source_content_sha256"]' in install_step


def test_backend_release_installs_numpy_before_native_runtime_probe():
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    install_step = workflow[
        workflow.index(
            "name: Install repaired wheel and prove metadata, catalog, and AVX-512 codegen"
        ) :
    ]
    numpy_install = "/tmp/wheelcheck/bin/pip install numpy"
    addon_install = "/tmp/wheelcheck/bin/pip install --no-deps dist-repaired/*.whl"
    runtime_probe = "name: Probe AVX-512 runtime when host supports x86-64-v4"
    assert install_step.index(numpy_install) < install_step.index(addon_install)
    assert install_step.index(addon_install) < install_step.index(runtime_probe)


def test_cuda12_periodic_graph_result_uses_class_owned_alias():
    header = (ROOT / "libsymmetrix/source/mace_nonlinear_kokkos.hpp").read_text()
    implementation = (
        ROOT / "libsymmetrix/source/mace_nonlinear_kokkos_impl.tpp"
    ).read_text()
    assert "using PeriodicFactorizedGraphResult =" in header
    assert "PeriodicFactorizedGraphResult prepare_periodic_factorized_graph(" in header
    assert (
        "typename MaceBackboneKokkosT<Precision>::PeriodicFactorizedGraphResult"
        in implementation
    )


def _cuda_wheel(
    tmp_path,
    *,
    descriptor=None,
    native=True,
    catalog=True,
    artifact=True,
    artifacts=None,
    include_descriptor_prebuilt=True,
):
    package = "symmetrix_backend_cuda13_sm120"
    descriptor = descriptor or {
        "distribution": "symmetrix-xl-cuda13-sm120",
        "backend": "cuda",
        "toolkit": "cuda13",
        "selector": "cuda13-sm120",
        "architecture": "sm120",
        "source_content_sha256": "a" * 64,
        "native_source_content_sha256": "b" * 64,
    }
    if artifacts is None:
        artifacts = []
        if artifact:
            artifacts.append(
                {
                    "operator": "R1",
                    "build_provenance": {
                        "source_content_sha256": "sha256:" + "a" * 64,
                    },
                }
            )
    payload = {
        "artifacts": artifacts,
    }
    if include_descriptor_prebuilt:
        descriptor["prebuilt_operator_artifacts"] = {
            "backend": "cuda",
            "target": "sm120",
            "artifact_count": len(artifacts),
            "catalog_sha256": hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
            "source_content_sha256": "a" * 64,
            "native_source_content_sha256": "b" * 64,
        }
    wheel = tmp_path / "wheel.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{package}/backend.json", json.dumps(descriptor))
        if native:
            archive.writestr(f"{package}/_native_cuda13_sm120.so", b"native")
        if catalog:
            archive.writestr(
                f"{package}/_operator_artifacts/catalog.json",
                json.dumps(payload),
            )
    return wheel


@pytest.fixture(autouse=True)
def _skip_common_wheel_audit(monkeypatch):
    monkeypatch.setattr(audit_cuda_release_wheel, "audit_wheel", lambda wheel: None)


def test_cuda_audit_accepts_valid_synthetic_wheel(tmp_path):
    result = audit_cuda_release_wheel.audit_cuda_wheel(
        _cuda_wheel(tmp_path), cuda_major="13", target="sm120"
    )
    assert result["selector"] == "cuda13-sm120"


def test_cuda_audit_derives_catalog_provenance_for_legacy_descriptor(tmp_path):
    result = audit_cuda_release_wheel.audit_cuda_wheel(
        _cuda_wheel(tmp_path, include_descriptor_prebuilt=False),
        cuda_major="13",
        target="sm120",
    )
    assert result["artifacts"] == 1


@pytest.mark.parametrize(
    "mutator",
    (
        lambda descriptor: descriptor.update(selector="cuda13-sm90"),
        lambda descriptor: descriptor.update(source_content_sha256="c" * 64),
        lambda descriptor: descriptor.update(native_source_content_sha256="c" * 64),
    ),
)
def test_cuda_audit_rejects_descriptor_or_provenance_mismatch(tmp_path, mutator):
    descriptor = {
        "distribution": "symmetrix-xl-cuda13-sm120",
        "backend": "cuda",
        "toolkit": "cuda13",
        "selector": "cuda13-sm120",
        "architecture": "sm120",
        "source_content_sha256": "a" * 64,
        "native_source_content_sha256": "b" * 64,
    }
    mutator(descriptor)
    with pytest.raises(Exception):
        audit_cuda_release_wheel.audit_cuda_wheel(
            _cuda_wheel(tmp_path, descriptor=descriptor),
            cuda_major="13",
            target="sm120",
        )


def _planned_cuda_catalog(source_sha256="a" * 64):
    plan = plan_foundation_operator_artifacts(
        manifest_path=ROOT
        / "symmetrix/source/symmetrix/foundation_operator_manifest.json",
        mode="r0",
        backend="cuda",
        target="sm120",
        source_content_sha256=source_sha256,
        floating_point_policy="cuda-fast-math",
    )
    return [
        {
            "identity": {
                "artifact_id": artifact["artifact_id"],
                "backend": "cuda",
                "target": "sm120",
            },
            "build_provenance": {
                "source_content_sha256": "sha256:" + source_sha256,
            },
        }
        for artifact in plan["artifacts"]
    ]


def test_cuda_audit_binds_catalog_to_the_deterministic_plan(tmp_path):
    manifest = (
        Path(__file__).resolve().parents[2]
        / "symmetrix/source/symmetrix/foundation_operator_manifest.json"
    )
    wheel = _cuda_wheel(tmp_path, artifact=False, artifacts=_planned_cuda_catalog())
    result = audit_cuda_release_wheel.audit_cuda_wheel(
        wheel,
        cuda_major="13",
        target="sm120",
        foundation_manifest=manifest,
    )
    assert result["artifacts"] == 6

    mutated = _planned_cuda_catalog()
    mutated[0]["identity"]["artifact_id"] = "0" * 64
    with pytest.raises(Exception, match="does not match the planned"):
        audit_cuda_release_wheel.audit_cuda_wheel(
            _cuda_wheel(tmp_path, artifact=False, artifacts=mutated),
            cuda_major="13",
            target="sm120",
            foundation_manifest=manifest,
        )

    truncated = _planned_cuda_catalog()[:-1]
    with pytest.raises(Exception, match="does not match the planned"):
        audit_cuda_release_wheel.audit_cuda_wheel(
            _cuda_wheel(tmp_path, artifact=False, artifacts=truncated),
            cuda_major="13",
            target="sm120",
            foundation_manifest=manifest,
        )


def test_cuda_release_audits_against_the_deterministic_plan():
    workflow = (ROOT / ".github/workflows/release-cuda-wheels.yaml").read_text()
    assert "--foundation-manifest" in workflow
    assert "foundation_operator_manifest.json" in workflow


def test_backend_release_derives_artifact_counts_from_the_plan():
    workflow = (ROOT / ".github/workflows/release-backend-wheels.yaml").read_text()
    assert "plan_foundation_operator_artifacts" in workflow
    assert "catalog_ids == planned_ids" in workflow
    assert 'artifact_count"] == 14' not in workflow
    assert 'artifact_count"] == 6' not in workflow


def test_qualification_workflows_resolve_required_manifest_node_ids():
    cuda = (ROOT / ".github/workflows/cuda-qualification.yaml").read_text()
    hip = (ROOT / ".github/workflows/hip-qualification.yaml").read_text()
    for workflow, manifests in (
        (
            cuda,
            (
                "test/cuda_compiler_required_tests.json",
                "test/cuda_runtime_required_tests.json",
                "test/cuda_staged_required_tests.json",
            ),
        ),
        (hip, ("test/hip_compiler_required_tests.json",)),
    ):
        for manifest in manifests:
            assert manifest in workflow, manifest
        assert 'pytest.main(["-q", *manifest["required_nodes"]])' in workflow
        # unprefixed manifest paths run from symmetrix/test and can never resolve
        assert "SYMMETRIX_REQUIRED_TEST_MANIFEST: cuda_" not in workflow
        assert "SYMMETRIX_REQUIRED_TEST_MANIFEST: hip_" not in workflow


@pytest.mark.parametrize(
    "kwargs", ({"native": False}, {"catalog": False}, {"artifact": False})
)
def test_cuda_audit_rejects_missing_release_payload(tmp_path, kwargs):
    with pytest.raises(Exception):
        audit_cuda_release_wheel.audit_cuda_wheel(
            _cuda_wheel(tmp_path, **kwargs), cuda_major="13", target="sm120"
        )
