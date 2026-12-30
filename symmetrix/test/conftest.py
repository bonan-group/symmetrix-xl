import gc
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from compact_r1_model import foundation_r1_test_model
from model_downloads import (
    macefield_model_path as cached_macefield_model_path,
)

_REQUIRED_NODES = set()
_REQUIRED_PASSED_CALLS = set()


DETERMINISTIC_REVERSE_STAGE_VARIANTS = {"r1_reverse": "deterministic"}


def host_target_is_loaded() -> bool:
    """Whether the loaded native backend admits the host stage target."""

    from symmetrix import symmetrix as native
    from symmetrix.pipeline_artifacts import _loaded_pipeline_target

    if not native._kokkos_is_initialized():
        native._init_kokkos()
    return _loaded_pipeline_target() == "host"


@contextmanager
def pin_deterministic_host_r1_reverse(applies: bool = True):
    """Yield whether ``r1_reverse`` loads as ``deterministic`` in the block.

    The default host body (``eb_tiled``) scatters source-row adjoints under
    per-row spinlocks, so two identical host sessions drift bitwise in the
    atomic-classified fields at two or more threads. ``deterministic`` is the
    opt-in source-row body and is no longer host-only (the device target
    serves its own source-row CSR body); this pin patches the host table
    only, so a device target keeps its own bundle and declared policy and
    yields ``False``. ``Pipeline`` derives its
    stage variants from the registry host table, so the pin replaces that table
    for the preparations inside the block, the seam
    ``foundation_stage_test_utils._open_pipeline_session`` already uses.
    """

    from symmetrix.foundation_pipeline_source import FoundationStageRegistry
    from symmetrix.foundation_pipeline_stages import HOST_STAGE_VARIANTS

    if not applies or not host_target_is_loaded():
        yield False
        return
    table = {**HOST_STAGE_VARIANTS, **DETERMINISTIC_REVERSE_STAGE_VARIANTS}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            FoundationStageRegistry,
            "HOST_STAGE_VARIANTS",
            property(lambda self: dict(table)),
        )
        yield True


# The normal internal verification run keeps one representative item per test
# function, or one smoke item for a fully extended module. Matrix-heavy
# families remain available through ``-m extended``.
# These modules are intentionally extended as a whole because their smoke
# value is already represented by neighboring tests, while their full matrices
# multiply geometries, precisions, schedules, and generated variants.
_EXTENDED_MODULES = frozenset(
    {
        "test_ase_omat_md_backend_scale.py",
        "test_build_tool.py",
        "test_d3_kokkos.py",
        "test_develop_build.py",
        "test_fourier_d3_capability.py",
        "test_fourier_d3_coordination.py",
        "test_fourier_d3_evaluator.py",
        "test_fourier_d3_factors.py",
        "test_fourier_d3_qualification.py",
        "test_fourier_d3_reciprocal.py",
        "test_fourier_d3_reference.py",
        "test_fourier_d3_reverse.py",
        "test_fourier_d3_storage.py",
        "test_jit.py",
        "test_jit_artifact_envelope.py",
        "test_jit_codegen.py",
        "test_jit_device_artifact.py",
        "test_jit_operator_artifact.py",
        "test_jit_operator_codegen.py",
        "test_mace_alchemical.py",
        "test_mace_kokkos_source_partitioning.py",
        "test_mace_les_calculator.py",
        "test_mace_les_jit.py",
        "test_mace_les_kokkos.py",
        "test_mace_polar_consumer.py",
        "test_mace_polar_frontend.py",
        "test_mace_streamed_edges.py",
        "test_prebuilt_operator_build.py",
        "test_polar_end_to_end_fixtures.py",
        "test_polar_mace_serial_benchmark.py",
        "test_polar_mh1_backbone_fixtures.py",
        "test_polar_paper_benchmark.py",
        "test_polar_oracle_fixtures.py",
        "test_polar_particle_mesh_workspace.py",
        "test_standard_mace_streamed_benchmark.py",
        "test_symmetrix_calc_jit.py",
    }
)

# These are the minimum ASE-backed end-to-end checks for the default profile.
# Keep the node IDs explicit so adding or reordering parameter cases cannot
# silently replace numerical coverage with a policy-only smoke test.
_STANDARD_E2E_NODEIDS = frozenset(
    {
        "test/test_symmetrix_calc.py::test_symmetrix_vs_pytorch",
        "test/test_mh1.py::test_generalized_mh1_generated_cuda_execution_matches_generic[c4-e2-b4-l2-linear]",
        "test/test_polar_end_to_end_fixtures.py::test_the_family_evaluates_the_total_energy_force_and_dipole[singlet-mol_h2o-S]",
        "test/test_polar_end_to_end_fixtures.py::test_the_family_evaluates_the_total_energy_force_and_dipole[field-bulk_w4-S]",
        "test/test_foundation_pipeline_cursor.py::test_evaluator_keeps_its_own_topology_when_another_shape_is_admitted[C128-e1-L1-2l-C128-e3-L1-2l]",
    }
)


def _mark_extended_matrix_cases(items):
    """Mark matrix expansion cases while retaining compact smoke coverage."""

    if any(
        not hasattr(item, "nodeid") or not hasattr(item, "originalname")
        for item in items
    ):
        return

    by_module = {}
    by_function = {}
    for item in items:
        module = item.nodeid.split("::", 1)[0].rsplit("/", 1)[-1]
        by_module.setdefault(module, []).append(item)
        function = (module, item.originalname)
        by_function.setdefault(function, []).append(item)

    extended_modules = set(_EXTENDED_MODULES)
    for module, module_items in by_module.items():
        if module in extended_modules:
            for item in module_items[1:]:
                if item.nodeid not in _STANDARD_E2E_NODEIDS:
                    item.add_marker(pytest.mark.extended)

    for (module, _), function_items in by_function.items():
        if module in extended_modules:
            continue
        for item in function_items[1:]:
            if item.nodeid not in _STANDARD_E2E_NODEIDS:
                item.add_marker(pytest.mark.extended)


def _require_macefield():
    try:
        from mace.modules.extensions import MACEField
    except (ImportError, AttributeError):
        pytest.skip(
            "mace-field is required; upstream mace-torch uses the same `mace` "
            "package name but does not provide mace.modules.extensions.MACEField"
        )
    return MACEField


def _native_capabilities():
    try:
        import symmetrix
    except ImportError:
        return {"available": False, "backend": "unavailable"}
    query = getattr(symmetrix, "_execution_device_execution_environment", None)
    if not callable(query):
        return {
            "available": True,
            "backend": "cuda"
            if getattr(symmetrix, "_kokkos_default_execution_space", lambda: "")()
            == "Cuda"
            else "host",
        }
    return dict(query())


def _required_test_manifest():
    manifest_path = os.environ.get("SYMMETRIX_REQUIRED_TEST_MANIFEST")
    if not manifest_path:
        return None
    return json.loads(Path(manifest_path).read_text())


def pytest_sessionstart(session):
    manifest = _required_test_manifest()
    if manifest is None:
        return
    import symmetrix

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    capabilities = _native_capabilities()
    validators = {
        "cuda_environment": lambda: (
            capabilities.get("available")
            and capabilities.get("backend") == "cuda"
            and capabilities.get("execution_space") == "Cuda"
            and capabilities.get("device_memory")
            and capabilities.get("compute_capability_code", 0) > 0
        ),
        "cuda_sm120": lambda: capabilities.get("compute_capability_code") == 120,
        "hip_environment": lambda: (
            capabilities.get("available")
            and capabilities.get("backend") == "hip"
            and capabilities.get("execution_space") == "HIP"
            and capabilities.get("device_memory")
            and str(capabilities.get("architecture", "")).startswith("gfx")
        ),
        "hip_sentinel": symmetrix._kokkos_device_sentinel,
    }
    required = manifest.get("required_capabilities", ())
    unknown = sorted(set(required) - validators.keys())
    if unknown:
        raise pytest.UsageError(
            "mandatory qualification capabilities have no validator: "
            + ", ".join(unknown)
        )
    failed = [name for name in required if not validators[name]()]
    if failed:
        raise pytest.UsageError(
            "mandatory qualification capabilities failed: " + ", ".join(failed)
        )


@pytest.fixture
def unpacked_r1(monkeypatch):
    """Compare the same R1 coefficients across staged and whole-module paths."""
    if _native_capabilities().get("backend") == "hip":
        monkeypatch.setenv("SYMMETRIX_R1_PACKED_BP8", "0")


@pytest.fixture(scope="session")
def accelerator_capabilities():
    """Normalized host/CUDA/HIP capability record for test selection."""
    import symmetrix

    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return _native_capabilities()


@pytest.fixture(scope="session")
def hip_compile_target(request):
    """Use the loaded HIP target, retaining a standalone compiler-only fixture."""
    if _native_capabilities().get("backend") == "hip":
        return request.getfixturevalue("accelerator_capabilities")
    return {
        "architecture": "gfx1151",
        "raw_agent_target": "gfx1151",
        "target_features": "",
        "compiler_offload_target": "gfx1151",
        "native_subgroup_width": 32,
        "compute_unit_count": 40,
    }


def pytest_collection_modifyitems(config, items):
    global _REQUIRED_NODES, _REQUIRED_PASSED_CALLS
    # item.keywords also contains parameter IDs. An invalid target named
    # "cuda" must still be tested on HIP and host.
    backend_markers = {"cuda", "hip", "gpu", "host"}
    backend = None
    for item in items:
        markers = backend_markers.intersection(
            mark.name for mark in item.iter_markers()
        )
        if not markers:
            continue
        if backend is None:
            backend = _native_capabilities().get("backend", "unavailable")
        if "cuda" in markers and backend != "cuda":
            item.add_marker(pytest.mark.skip(reason="requires the CUDA backend"))
        if "hip" in markers and backend != "hip":
            item.add_marker(pytest.mark.skip(reason="requires the HIP backend"))
        if "gpu" in markers and backend not in ("cuda", "hip"):
            item.add_marker(pytest.mark.skip(reason="requires an accelerator backend"))
        if "host" in markers and backend != "host":
            item.add_marker(pytest.mark.skip(reason="requires a host backend"))

    if _required_test_manifest() is None:
        _mark_extended_matrix_cases(items)
        for item in items:
            if "performance" in item.keywords or "slow" in item.keywords:
                item.add_marker(pytest.mark.extended)

    manifest = _required_test_manifest()
    if manifest is None:
        return
    required = set(manifest.get("required_nodes", ()))
    _REQUIRED_NODES = required
    _REQUIRED_PASSED_CALLS = set()
    collected = {item.nodeid for item in items}
    missing = sorted(required - collected)
    if missing:
        raise pytest.UsageError(
            "mandatory qualification nodes were not collected: " + ", ".join(missing)
        )


# The released HIP disposition refuses the factored layer-0 arm and the
# factored reverse arm by name (the named test is
# `test_mh1_hip_disposition.py` and the device tests assert the same reason).
# Those refusals are the recorded outcome, not a gap, so the required-node gate
# accepts exactly these skip reasons.
_APPROVED_DISPOSITION_SKIP_REASONS = frozenset(
    {
        "the factored l0 arm is refused by name on HIP builds (approved disposition)",
        "the factored reverse arm is refused by name on HIP builds (approved disposition)",
    }
)


def _is_approved_disposition_skip(report):
    if report.when != "call" or not report.skipped:
        return False
    longrepr = report.longrepr
    if not (isinstance(longrepr, tuple) and len(longrepr) == 3):
        return False
    reason = str(longrepr[2]).strip()
    if reason.startswith("Skipped: "):
        reason = reason[len("Skipped: ") :]
    return reason in _APPROVED_DISPOSITION_SKIP_REASONS


def pytest_runtest_logreport(report):
    manifest = _required_test_manifest()
    if manifest is None:
        return
    required = set(manifest.get("required_nodes", ()))
    if report.nodeid not in required:
        return
    if report.when != "call":
        return
    if report.passed and not getattr(report, "wasxfail", False):
        _REQUIRED_PASSED_CALLS.add(report.nodeid)
    elif _is_approved_disposition_skip(report):
        _REQUIRED_PASSED_CALLS.add(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    missing = sorted(_REQUIRED_NODES - _REQUIRED_PASSED_CALLS)
    if missing:
        terminal = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminal is not None:
            terminal.write_line(
                "mandatory qualification nodes did not pass normally: "
                + ", ".join(missing),
                red=True,
            )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session", autouse=True)
def finalize_kokkos_after_tests(request):
    yield

    import symmetrix

    if symmetrix.selected_backend() is None:
        return
    native = symmetrix.load_backend()
    # Pytest retains every item's `funcargs` until the session ends, and a
    # function-scoped fixture value there can be an untracked pybind11 handle
    # (an `_Mh1PipelineWorkspace`) that owns Kokkos views.  `gc.collect()`
    # cannot see an untracked object, so without this the handle outlives
    # `Kokkos::finalize()` and its views are destroyed afterwards, which aborts
    # the process at interpreter exit.  Drop the retained fixture values first.
    for item in getattr(request.session, "items", ()):
        funcargs = getattr(item, "funcargs", None)
        if isinstance(funcargs, dict):
            funcargs.clear()
    # Pytest retains failed-call tracebacks until session teardown.  Those
    # frames can keep an ASE calculator (and its native evaluator) alive even
    # after the test body has returned.  Do not turn the original test failure
    # into a secondary teardown error; a clean session still requires strict
    # evaluator ownership before finalizing Kokkos.
    for _ in range(3):
        if gc.collect() == 0:
            break
    if not native._kokkos_is_initialized():
        return
    live = getattr(native, "_kokkos_live_object_count", lambda: 0)()
    if live:
        if request.session.testsfailed:
            return
        raise RuntimeError(
            "Cannot finalize Kokkos while "
            f"{live} Symmetrix evaluator object(s) are alive."
        )
    native._finalize_kokkos()


@pytest.fixture(scope="session")
def generated_standard_mace_zbl_model(tmp_path_factory):
    contract_path = (
        Path(__file__).resolve().parent
        / "data"
        / "execution_contracts"
        / "jit_r1_fixture_c4_e3_l0_contract.json"
    )
    model = foundation_r1_test_model(
        json.loads(contract_path.read_text()), atomic_numbers=(1, 8)
    )
    model.update(
        {
            "has_zbl": True,
            "zbl_a_exp": 0.3,
            "zbl_a_prefactor": 0.4543,
            "zbl_c": [0.1818, 0.5099, 0.2802, 0.02817],
            "zbl_covalent_radii": [1.0] * 119,
            "zbl_p": 6,
        }
    )
    # Keep the integration fixture's energy purely ZBL so its expected value
    # is independent of the generated MACE weights.
    model["readout_2_weights_1"] = [0.0] * len(model["readout_2_weights_1"])
    model["readout_2_weights_2"] = [0.0] * len(model["readout_2_weights_2"])
    output = tmp_path_factory.mktemp("standard-mace-zbl") / "model.json"
    output.write_text(json.dumps(model, separators=(",", ":")))
    return output


@pytest.fixture(scope="session")
def compact_mace_model(tmp_path_factory):
    """A compact MH-0 MACE model exported from the cached foundation checkpoint.

    The original Symmetrix pair-spline format (named v1 here) is retired, so a
    v1 model can no longer be loaded through a calculator.
    This fixture performs the conversion the changelog documents: it exports the
    cached trained MACE-MP-0b3-medium checkpoint in the compact radial
    representation both routings stream.

    The export uses the extractor's default spline resolution, so the model is
    the trained checkpoint and not a coarse approximation of it.  A test that
    compares against an external oracle (the PyTorch calculator, a published
    energy) should still convert its own checkpoint at the resolution its
    tolerance needs rather than assume this one.
    """

    try:
        from mace.calculators.foundations_models import download_mace_mp_checkpoint
        from symmetrix.extract_mace_data import extract_mace_data
    except ImportError as exc:  # pragma: no cover - depends on mace-torch
        pytest.skip(f"the MACE checkpoint exporter is unavailable: {exc}")

    try:
        checkpoint = download_mace_mp_checkpoint("medium")
    except Exception as exc:  # pragma: no cover - offline
        pytest.skip(f"the MACE foundation checkpoint is unavailable: {exc}")

    try:
        data = extract_mace_data(checkpoint)
    except (FileNotFoundError, RuntimeError) as exc:  # pragma: no cover - offline
        pytest.skip(f"the MACE foundation checkpoint is unusable: {exc}")

    root = tmp_path_factory.mktemp("compact-mace")
    path = root / "mace-mp-0b3-medium-compact.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


@pytest.fixture(scope="session")
def macefield_model_path():
    _require_macefield()
    try:
        return cached_macefield_model_path()
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(str(exc))
