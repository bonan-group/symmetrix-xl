import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from symmetrix import backend_loader


def _installed_frontend_version():
    return backend_loader._cpu_descriptor("0.0.1").frontend_version


FRONTEND_VERSION = _installed_frontend_version()


def test_cpu_descriptor_searches_editable_package_paths(tmp_path, monkeypatch):
    source_package = tmp_path / "source" / "symmetrix"
    installed_package = tmp_path / "site-packages" / "symmetrix"
    source_package.mkdir(parents=True)
    installed_package.mkdir(parents=True)
    descriptor_path = installed_package / "_backend_cpu.json"
    descriptor_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selector": "cpu",
                "backend": "cpu",
                "architecture": "native",
                "distribution": "symmetrix-xl",
                "frontend_version": FRONTEND_VERSION,
                "native_abi": 1,
                "package": "symmetrix",
                "module": "_native_cpu",
                "source_commit": "4e080a5",
                "source_content_sha256": "a" * 64,
                "native_source_content_sha256": "b" * 64,
                "source_dirty": True,
            }
        )
    )
    monkeypatch.setattr(
        sys.modules["symmetrix"],
        "__path__",
        [str(source_package), str(installed_package)],
    )
    monkeypatch.setattr(
        backend_loader, "__file__", str(source_package / "backend_loader.py")
    )

    descriptor = backend_loader._cpu_descriptor(FRONTEND_VERSION)

    assert descriptor.descriptor_path == str(descriptor_path)
    assert descriptor.source_commit == "4e080a5"
    assert descriptor.source_content_sha256 == "a" * 64
    assert descriptor.native_source_content_sha256 == "b" * 64
    assert descriptor.source_dirty is True


def _descriptor(tmp_path, **overrides):
    value = {
        "schema_version": 1,
        "selector": "cuda13-sm120",
        "backend": "cuda",
        "architecture": "sm120",
        "distribution": "symmetrix-xl-cuda13-sm120",
        "frontend_version": FRONTEND_VERSION,
        "native_abi": 1,
        "package": "symmetrix_backend_cuda13_sm120",
        "module": "_native_cuda13_sm120",
        "toolkit": "cuda13",
    }
    value.update(overrides)
    path = tmp_path / "symmetrix_backend_cuda13_sm120/backend.json"
    path.parent.mkdir()
    path.write_text(json.dumps(value))
    return path


def _entry_point(path):
    root = path.parents[1]
    distribution = SimpleNamespace(locate_file=lambda relative: root / relative)
    return SimpleNamespace(
        name="cuda13-sm120",
        value="symmetrix_backend_cuda13_sm120",
        dist=distribution,
    )


def test_descriptor_discovery_does_not_import_native_module(tmp_path, monkeypatch):
    path = _descriptor(tmp_path, source_content_sha256="a" * 64)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))
    loaded_before = backend_loader._native_module

    descriptors = backend_loader.discover_backends(FRONTEND_VERSION)

    assert [item.selector for item in descriptors] == ["cpu", "cuda13-sm120"]
    assert descriptors[1].source_content_sha256 == "a" * 64
    assert backend_loader._native_module is loaded_before


def test_descriptor_rejects_malformed_source_fingerprint(tmp_path):
    path = _descriptor(tmp_path, source_content_sha256="not-a-sha256")
    with pytest.raises(
        backend_loader.BackendError, match="invalid source_content_sha256"
    ):
        backend_loader._read_descriptor(path)


def test_backend_load_rejects_native_module_without_required_identity(
    tmp_path, monkeypatch
):
    path = _descriptor(
        tmp_path,
        native_source_content_sha256="a" * 64,
    )
    descriptor = backend_loader._read_descriptor(path)
    monkeypatch.setattr(
        backend_loader, "select_backend", lambda *_args, **_kwargs: descriptor
    )
    monkeypatch.setattr(
        backend_loader.importlib,
        "import_module",
        lambda _name: object(),
    )
    monkeypatch.setattr(backend_loader, "_native_module", None)
    monkeypatch.setattr(backend_loader, "_selected", None)
    with pytest.raises(
        backend_loader.BackendError, match="does not report native source"
    ):
        backend_loader.load_backend(FRONTEND_VERSION, "cuda13-sm120")


def test_backend_load_rejects_descriptor_native_dirty_disagreement(
    tmp_path, monkeypatch
):
    path = _descriptor(tmp_path, source_dirty=False)
    descriptor = backend_loader._read_descriptor(path)
    native = SimpleNamespace(
        _backend_build_info=lambda: {
            "native_abi": 1,
            "backend": "cuda",
            "architecture": "sm120",
            "distribution": "symmetrix-xl-cuda13-sm120",
            "source_dirty": True,
        }
    )
    monkeypatch.setattr(
        backend_loader, "select_backend", lambda *_args, **_kwargs: descriptor
    )
    monkeypatch.setattr(backend_loader.importlib, "import_module", lambda _name: native)
    monkeypatch.setattr(backend_loader, "_native_module", None)
    monkeypatch.setattr(backend_loader, "_selected", None)

    with pytest.raises(backend_loader.BackendError, match="reports source_dirty"):
        backend_loader.load_backend(FRONTEND_VERSION, "cuda13-sm120")


def test_automatic_selection_requires_exact_visible_architecture(tmp_path, monkeypatch):
    path = _descriptor(tmp_path)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": {"sm120"}, "hip": set()}
    )
    assert (
        backend_loader.select_backend(FRONTEND_VERSION, "auto").selector
        == "cuda13-sm120"
    )

    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": {"sm90"}, "hip": set()}
    )
    assert backend_loader.select_backend(FRONTEND_VERSION, "auto").selector == "cpu"


def test_backend_inventory_marks_exact_accelerator_as_usable(tmp_path, monkeypatch):
    path = _descriptor(tmp_path)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": {"sm120"}, "hip": set()}
    )

    inventory = backend_loader.backend_inventory(FRONTEND_VERSION)
    by_selector = {item["selector"]: item for item in inventory}

    assert by_selector["cuda13-sm120"]["availability"]["status"] == "usable"
    assert by_selector["cpu"]["availability"]["status"] == "fallback"


def test_backend_inventory_explains_incompatible_accelerator(tmp_path, monkeypatch):
    path = _descriptor(tmp_path)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": {"sm90"}, "hip": set()}
    )

    inventory = backend_loader.backend_inventory(FRONTEND_VERSION)
    gpu = next(item for item in inventory if item["backend"] == "cuda")

    assert gpu["availability"] == {
        "status": "incompatible",
        "reason": "requires sm120; visible cuda targets: sm90",
    }


def test_explicit_incompatible_backend_fails_before_import(tmp_path, monkeypatch):
    path = _descriptor(tmp_path, frontend_version="9.0")
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))

    with pytest.raises(backend_loader.BackendError, match="requires symmetrix 9.0"):
        backend_loader.select_backend(FRONTEND_VERSION, "cuda13-sm120")


def test_missing_backend_error_provides_install_command(monkeypatch):
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: ())

    with pytest.raises(
        backend_loader.BackendError, match="pip install symmetrix-xl-cuda13-sm120"
    ):
        backend_loader.select_backend(FRONTEND_VERSION, "cuda13-sm120")


def test_explicit_backend_rejects_wrong_visible_device(tmp_path, monkeypatch):
    path = _descriptor(tmp_path)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (_entry_point(path),))
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": {"sm90"}, "hip": set()}
    )

    with pytest.raises(backend_loader.BackendError, match="requires sm120"):
        backend_loader.select_backend(FRONTEND_VERSION, "cuda13-sm120")


def test_duplicate_selector_is_rejected(tmp_path, monkeypatch):
    first = _descriptor(tmp_path)
    second_root = tmp_path / "other"
    second_root.mkdir()
    second = _descriptor(second_root)
    monkeypatch.setattr(
        backend_loader,
        "_entry_points",
        lambda: (_entry_point(first), _entry_point(second)),
    )

    with pytest.raises(backend_loader.BackendError, match="duplicate backend selector"):
        backend_loader.discover_backends(FRONTEND_VERSION)


def _cpu_v4_entry_point(tmp_path):
    value = {
        "schema_version": 1,
        "selector": "cpu-avx512",
        "backend": "cpu",
        "architecture": "x86-64-v4",
        "distribution": "symmetrix-xl-cpu-avx512",
        "frontend_version": FRONTEND_VERSION,
        "native_abi": 1,
        "package": "symmetrix_backend_cpu_avx512",
        "module": "_native_cpu_avx512",
        "toolkit": "",
    }
    package = "symmetrix_backend_cpu_avx512"
    path = tmp_path / package / "backend.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    distribution = SimpleNamespace(locate_file=lambda relative: tmp_path / relative)
    return SimpleNamespace(
        name="cpu-avx512",
        value=package,
        dist=distribution,
    )


def _no_gpus():
    return lambda: {"cuda": set(), "hip": set()}


def _baseline_cpu_descriptor():
    return backend_loader.BackendDescriptor(
        selector="cpu",
        backend="cpu",
        architecture="native-or-wheel-baseline",
        distribution="symmetrix-xl",
        frontend_version=FRONTEND_VERSION,
        native_abi=1,
        package="symmetrix",
        module="_native_cpu",
    )


def test_cpu_v4_addon_is_preferred_over_baseline_on_avx512_host(tmp_path, monkeypatch):
    monkeypatch.setattr(
        backend_loader, "_entry_points", lambda: (_cpu_v4_entry_point(tmp_path),)
    )
    monkeypatch.setattr(backend_loader, "_visible_targets", _no_gpus())
    monkeypatch.setattr(
        backend_loader,
        "_host_cpu_flags",
        lambda: backend_loader._V3_CPU_FLAGS | backend_loader._V4_CPU_FLAGS,
    )
    monkeypatch.setattr(
        backend_loader, "_cpu_descriptor", lambda version: _baseline_cpu_descriptor()
    )

    assert (
        backend_loader.select_backend(FRONTEND_VERSION, "auto").selector == "cpu-avx512"
    )


def _local_native_descriptor():
    return backend_loader.BackendDescriptor(
        selector="cpu",
        backend="cpu",
        architecture="native",
        distribution="symmetrix-xl",
        frontend_version=FRONTEND_VERSION,
        native_abi=1,
        package="symmetrix",
        module="_native_cpu",
    )


@pytest.mark.parametrize(
    ("descriptor_updates", "build_updates", "message"),
    [
        ({"source_commit": "4e080a5"}, {"source_commit": "other"}, "source commit"),
        ({"source_dirty": False}, {"source_dirty": True}, "source_dirty"),
    ],
)
def test_backend_load_rejects_native_commit_or_dirty_mismatch(
    monkeypatch, descriptor_updates, build_updates, message
):
    descriptor = replace(_local_native_descriptor(), **descriptor_updates)
    build_info = {
        "native_abi": 1,
        "backend": "cpu",
        "distribution": "symmetrix-xl",
        "architecture": "native",
        **build_updates,
    }
    native = SimpleNamespace(_backend_build_info=lambda: build_info)
    monkeypatch.setattr(
        backend_loader, "select_backend", lambda *_args, **_kwargs: descriptor
    )
    monkeypatch.setattr(
        backend_loader.importlib,
        "import_module",
        lambda _name: native,
    )
    monkeypatch.setattr(backend_loader, "_native_module", None)
    monkeypatch.setattr(backend_loader, "_selected", None)

    with pytest.raises(backend_loader.BackendError, match=message):
        backend_loader.load_backend(FRONTEND_VERSION, "cpu")


def test_native_cpu_priority_exceeds_matching_v4_level():
    native = _local_native_descriptor()
    v4 = replace(
        native,
        selector="cpu-avx512",
        architecture="x86-64-v4",
        distribution="symmetrix-xl-cpu-avx512",
    )

    assert backend_loader._cpu_backend_priority(
        native, 4
    ) > backend_loader._cpu_backend_priority(v4, 4)


def test_local_native_build_wins_over_avx512_addon_on_avx512_host(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        backend_loader, "_entry_points", lambda: (_cpu_v4_entry_point(tmp_path),)
    )
    monkeypatch.setattr(backend_loader, "_visible_targets", _no_gpus())
    monkeypatch.setattr(
        backend_loader,
        "_host_cpu_flags",
        lambda: backend_loader._V3_CPU_FLAGS | backend_loader._V4_CPU_FLAGS,
    )
    monkeypatch.setattr(
        backend_loader, "_cpu_descriptor", lambda version: _local_native_descriptor()
    )

    assert backend_loader.select_backend(FRONTEND_VERSION, "auto").selector == "cpu"


def test_cpu_v4_addon_is_skipped_on_v3_host(tmp_path, monkeypatch):
    monkeypatch.setattr(
        backend_loader, "_entry_points", lambda: (_cpu_v4_entry_point(tmp_path),)
    )
    monkeypatch.setattr(backend_loader, "_visible_targets", _no_gpus())
    monkeypatch.setattr(
        backend_loader, "_host_cpu_flags", lambda: set(backend_loader._V3_CPU_FLAGS)
    )

    assert backend_loader.select_backend(FRONTEND_VERSION, "auto").selector == "cpu"

    with pytest.raises(backend_loader.BackendError, match="requires x86-64-v4"):
        backend_loader.select_backend(FRONTEND_VERSION, "cpu-avx512")


def test_backend_inventory_marks_v4_preferred_over_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(
        backend_loader, "_entry_points", lambda: (_cpu_v4_entry_point(tmp_path),)
    )
    monkeypatch.setattr(backend_loader, "_visible_targets", _no_gpus())
    monkeypatch.setattr(
        backend_loader,
        "_host_cpu_flags",
        lambda: backend_loader._V3_CPU_FLAGS | backend_loader._V4_CPU_FLAGS,
    )
    monkeypatch.setattr(
        backend_loader, "_cpu_descriptor", lambda version: _baseline_cpu_descriptor()
    )

    inventory = backend_loader.backend_inventory(FRONTEND_VERSION)
    by_selector = {item["selector"]: item for item in inventory}

    assert by_selector["cpu-avx512"]["availability"] == {
        "status": "usable",
        "reason": "preferred CPU backend for this host",
    }
    assert by_selector["cpu"]["availability"] == {
        "status": "fallback",
        "reason": "usable when explicitly selected",
    }


def _dtk_entry_point(tmp_path, release: str):
    toolkit = f"dtk{release}"
    selector = f"{toolkit}-gfx928"
    pkg = f"symmetrix_backend_{toolkit}_gfx928"
    path = tmp_path / pkg / "backend.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selector": selector,
                "backend": "hip",
                "architecture": "gfx928",
                "distribution": f"symmetrix-xl-{selector}",
                "frontend_version": FRONTEND_VERSION,
                "native_abi": 1,
                "package": pkg,
                "module": f"_native_{toolkit}_gfx928",
                "toolkit": toolkit,
            }
        )
    )
    distribution = SimpleNamespace(locate_file=lambda relative: tmp_path / relative)
    return SimpleNamespace(name=selector, value=pkg, dist=distribution)


def test_dtk_backend_auto_selects_matching_host_dtk_and_rejects_mismatch(
    tmp_path, monkeypatch
):
    import symmetrix.dtk_runtime as dtk_runtime

    assert dtk_runtime.parse_dtk_major("26.04.1") == "26"
    assert dtk_runtime.parse_dtk_major("26.10") == "26"
    assert dtk_runtime.parse_dtk_major("dtk-26.04") == "26"
    assert dtk_runtime.parse_dtk_major("2604") == "26"
    assert dtk_runtime.parse_dtk_major("dtk26") == "26"
    assert dtk_runtime.parse_dtk_major("26") == "26"

    ep25 = _dtk_entry_point(tmp_path, "25")
    ep26 = _dtk_entry_point(tmp_path, "26")
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (ep25, ep26))
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": set(), "hip": {"gfx928"}}
    )
    monkeypatch.setattr(
        dtk_runtime,
        "detect_host_dtk",
        lambda: {
            "root": "/opt/dtk-26.10",
            "major": "26",
            "release": "26",
            "toolkit": "dtk26",
            "source": "/opt/dtk-26.10/.info/version",
        },
    )

    assert (
        backend_loader.select_backend(FRONTEND_VERSION, "auto").selector
        == "dtk26-gfx928"
    )
    with pytest.raises(
        backend_loader.BackendError,
        match="requires Hygon DTK 25.x, but host DTK is 26.x",
    ):
        backend_loader.select_backend(FRONTEND_VERSION, "dtk25-gfx928")

    inventory = {
        item["selector"]: item
        for item in backend_loader.backend_inventory(FRONTEND_VERSION)
    }
    assert inventory["dtk26-gfx928"]["availability"]["status"] == "usable"
    assert inventory["dtk25-gfx928"]["availability"]["status"] == "incompatible"
    assert "host DTK is 26.x" in inventory["dtk25-gfx928"]["availability"]["reason"]


def test_dtk_backend_load_preloads_host_dtk_libraries(tmp_path, monkeypatch):
    import symmetrix.dtk_runtime as dtk_runtime

    ep26 = _dtk_entry_point(tmp_path, "26")
    descriptor = backend_loader._read_descriptor(
        tmp_path / "symmetrix_backend_dtk26_gfx928/backend.json"
    )
    preloaded = []
    monkeypatch.setattr(
        backend_loader, "select_backend", lambda *_args, **_kwargs: descriptor
    )
    monkeypatch.setattr(
        dtk_runtime,
        "preload_dtk_libraries",
        lambda toolkit: preloaded.append(toolkit) or ("/opt/dtk/lib/libamdhip64.so",),
    )
    native = SimpleNamespace(
        _backend_build_info=lambda: {
            "native_abi": 1,
            "backend": "hip",
            "architecture": "gfx928",
            "distribution": "symmetrix-xl-dtk26-gfx928",
        }
    )
    monkeypatch.setattr(backend_loader.importlib, "import_module", lambda _name: native)
    monkeypatch.setattr(backend_loader, "_native_module", None)
    monkeypatch.setattr(backend_loader, "_selected", None)
    monkeypatch.setattr(backend_loader, "_entry_points", lambda: (ep26,))

    # A successful load replaces this alias. Restore it at teardown so
    # later compiler calls still reach the real extension.
    monkeypatch.delitem(sys.modules, "symmetrix.symmetrix", raising=False)
    loaded = backend_loader.load_backend(FRONTEND_VERSION, "dtk26-gfx928")
    assert loaded is native
    assert preloaded == ["dtk26"]


def test_cli_auto_backend_resolution_selects_dtk_on_dcu_host(monkeypatch):
    import symmetrix.cli.main as cli_main
    import symmetrix.dtk_runtime as dtk_runtime

    assert cli_main._BACKEND_SELECTOR.fullmatch("dtk26-gfx928") is not None
    assert cli_main._BACKEND_SELECTOR.fullmatch("dtk26-gfx936") is not None
    assert "dtk" in cli_main._source_build_hint("dtk26-gfx928")
    assert "gfx936" in cli_main._source_build_hint("dtk26-gfx936")
    monkeypatch.setattr(
        backend_loader, "_visible_targets", lambda: {"cuda": set(), "hip": {"gfx928"}}
    )
    monkeypatch.setattr(
        dtk_runtime,
        "detect_host_dtk",
        lambda: {
            "root": "/opt/dtk-26.04",
            "major": "26",
            "release": "26",
            "toolkit": "dtk26",
            "source": "/opt/dtk-26.04/.info/version",
        },
    )
    selector, info = cli_main._automatic_backend_resolution()
    assert selector == "dtk26-gfx928"
    assert "26" in info["toolkit"]


def test_dtk_runtime_discovers_dtkroot_and_hyhal_lib_dirs(tmp_path, monkeypatch):
    import symmetrix.dtk_runtime as dtk_runtime

    dtk_dir = tmp_path / "dtk-26.04"
    (dtk_dir / "lib").mkdir(parents=True)
    (dtk_dir / "dcc/bin").mkdir(parents=True)
    (dtk_dir / "dcc/bin/dcc").write_text("#!/bin/sh\n")
    hyhal_dir = tmp_path / "hyhal"
    (hyhal_dir / "lib").mkdir(parents=True)
    (hyhal_dir / "lib64").mkdir(parents=True)

    for var in ("DTK_ROOT", "ROCM_PATH", "HIP_PATH", "SYMMETRIX_DTK_VERSION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DTKROOT", str(dtk_dir))
    monkeypatch.setenv("HYHAL_PATH", str(hyhal_dir))
    monkeypatch.setattr(dtk_runtime.shutil, "which", lambda _name: None)

    host = dtk_runtime.detect_host_dtk()
    assert host is not None
    assert host["root"] == str(dtk_dir)
    assert host["major"] == "26"
    assert host["toolkit"] == "dtk26"

    dirs = dtk_runtime.dtk_library_directories(host)
    assert (dtk_dir / "lib").resolve() in dirs
    assert (hyhal_dir / "lib").resolve() in dirs
    assert (hyhal_dir / "lib64").resolve() in dirs
