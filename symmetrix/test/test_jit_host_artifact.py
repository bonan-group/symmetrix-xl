import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from symmetrix import jit as jit_runtime
from symmetrix import mace_jit_host_artifact as host_artifact
from symmetrix.cli import prepare_jit_host_artifact as artifact_cli


class _Evaluator:
    def __init__(self):
        self.events = []
        self.jit_host_plugin_ready = False
        self.jit_host_plugin_artifact_id = ""

    def set_streamed_edges(self, mode):
        self.events.append(("mode", mode))

    def _load_jit_host_plugin(self, path):
        self.events.append(("load", path))
        self.jit_host_plugin_ready = True
        self.jit_host_plugin_artifact_id = "artifact-a"


@pytest.fixture(autouse=True)
def _accept_lightweight_prepared_results(monkeypatch):
    validate_entry = jit_runtime._validated_entry

    def validate_real_entries(entry, cache_key, inputs):
        if cache_key.startswith("cache-"):
            return None
        return validate_entry(entry, cache_key, inputs)

    monkeypatch.setattr(jit_runtime, "_validated_entry", validate_real_entries)


def _model(tmp_path, model_type="MACE"):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            {
                "model_type": model_type,
                "execution_contracts": {"R1": {"fixture": "contract-a"}},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("model_type", "class_name"),
    [
        ("MACE", "MACEKokkosFloat"),
        ("MACELES", "MACELESKokkosFloat"),
    ],
)
def test_prepare_host_artifact_without_ase_calculator(
    monkeypatch, tmp_path, model_type, class_name
):
    evaluator = _Evaluator()
    initialized = []
    artifact = tmp_path / "plugin.so"
    manifest = tmp_path / "manifest.json"
    prepare_calls = []

    monkeypatch.setattr(
        host_artifact.symmetrix, "_kokkos_is_initialized", lambda: False
    )
    monkeypatch.setattr(
        host_artifact.symmetrix, "_init_kokkos", lambda: initialized.append(True)
    )
    monkeypatch.setattr(
        host_artifact.symmetrix, "_kokkos_default_execution_space", lambda: "OpenMP"
    )
    monkeypatch.setattr(
        host_artifact.symmetrix,
        "_required_jit_generation_version",
        lambda: host_artifact.JIT_GENERATION_VERSION,
    )
    monkeypatch.setattr(host_artifact.symmetrix, class_name, lambda path: evaluator)
    monkeypatch.setattr(
        host_artifact,
        "jit_r1_host_plugin_metadata",
        lambda contract, precision: {
            "abi": "abi-a",
            "abi_version": 2,
            "artifact_id": "artifact-a",
            "contract_fingerprint": "sha256:" + "1" * 64,
            "semantic_fingerprint": "sha256:" + "2" * 64,
            "structure_fingerprint": "sha256:" + "3" * 64,
        },
    )
    monkeypatch.setattr(
        host_artifact,
        "render_jit_r1_host_plugin",
        lambda contract, precision: "host source",
    )

    def prepare(source, **arguments):
        prepare_calls.append((source, arguments))
        return SimpleNamespace(
            status="built",
            available=True,
            cache_key="cache-a",
            artifact_path=artifact,
            manifest_path=manifest,
            manifest={"key_inputs": {"fixture": "host"}},
            diagnostics=("compiled",),
            reason=None,
        )

    monkeypatch.setattr(host_artifact, "prepare_jit_artifact", prepare)

    result = host_artifact.prepare_jit_host_artifact(
        _model(tmp_path, model_type),
        precision="float32",
        cache_root=tmp_path / "cache",
        host_target="portable",
    )

    assert initialized == [True]
    assert evaluator.events == [("mode", "direct"), ("load", str(artifact))]
    assert prepare_calls[0][0] == "host source"
    assert prepare_calls[0][1]["cache_root"] == tmp_path / "cache"
    assert prepare_calls[0][1]["host_target"] == "portable"
    assert result.artifact_path == artifact
    assert result.artifact_id == "artifact-a"
    assert result.model_type == model_type
    assert result.as_dict()["backend"] == "host"
    assert result.as_dict()["environment"]["execution_space"] == "OpenMP"


def test_prepare_host_artifact_rejects_device_execution(monkeypatch, tmp_path):
    evaluator = _Evaluator()
    monkeypatch.setattr(host_artifact.symmetrix, "_kokkos_is_initialized", lambda: True)
    monkeypatch.setattr(
        host_artifact.symmetrix, "MACEKokkosFloat", lambda path: evaluator
    )
    monkeypatch.setattr(
        host_artifact.symmetrix, "_kokkos_default_execution_space", lambda: "Cuda"
    )

    with pytest.raises(
        host_artifact.JitHostArtifactError,
        match="require a Serial or OpenMP Kokkos build",
    ):
        host_artifact.prepare_jit_host_artifact(_model(tmp_path), precision="float32")

    assert evaluator.events == [("mode", "direct")]


@pytest.mark.parametrize("contracts", [None, [], "invalid"])
def test_prepare_host_artifact_rejects_malformed_contract_container(
    tmp_path, contracts
):
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps({"model_type": "MACE", "execution_contracts": contracts}),
        encoding="utf-8",
    )

    with pytest.raises(
        host_artifact.JitHostArtifactError,
        match="does not contain an Execution contracts object",
    ):
        host_artifact.prepare_jit_host_artifact(model, precision="float32")


def test_prepare_host_artifact_cli_path_only(monkeypatch, capsys, tmp_path):
    artifact = tmp_path / "plugin.so"
    result = SimpleNamespace(artifact_path=artifact)
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        artifact_cli, "prepare_jit_host_artifact", lambda *args, **kwargs: result
    )

    status = artifact_cli.main(
        ["--model", "model.json", "--precision", "float32", "--path-only"]
    )

    captured = capsys.readouterr()
    assert status == 0
    assert captured.out == f"{artifact}\n"
    assert captured.err == ""


def test_prepare_host_artifact_cli_reports_structured_cleanup_error(
    monkeypatch, capsys, tmp_path
):
    result = SimpleNamespace(artifact_path=tmp_path / "plugin.so")
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: False
    )
    monkeypatch.setattr(
        artifact_cli, "prepare_jit_host_artifact", lambda *args, **kwargs: result
    )

    def fail_cleanup(initialized_before):
        raise ValueError("cleanup failed")

    monkeypatch.setattr(artifact_cli, "_finalize_owned_kokkos", fail_cleanup)

    status = artifact_cli.main(["--model", "model.json", "--precision", "float32"])

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    assert json.loads(captured.err)["reason"] == (
        "could not finalize the CLI-owned Kokkos runtime: cleanup failed"
    )


def test_prepare_host_artifact_with_low_memory_operators(monkeypatch, tmp_path):
    """The staged-MH0 fragment's M0/R0 records come from the shared planner."""

    evaluator = _Evaluator()
    artifact = tmp_path / "plugin.so"
    operator_records = {
        "M0": {
            "implementation": "host_plugin",
            "artifact_path": str(tmp_path / "m0.so"),
            "schedule": "chunk32",
        },
        "R0": {
            "implementation": "generated",
            "backend": "host",
            "artifact_origin": "runtime",
            "artifact_path": str(tmp_path / "r0.so"),
        },
    }
    monkeypatch.setattr(
        host_artifact.symmetrix, "_kokkos_is_initialized", lambda: False
    )
    monkeypatch.setattr(host_artifact.symmetrix, "_init_kokkos", lambda: None)
    monkeypatch.setattr(
        host_artifact.symmetrix, "_kokkos_default_execution_space", lambda: "OpenMP"
    )
    monkeypatch.setattr(
        host_artifact.symmetrix,
        "_required_jit_generation_version",
        lambda: host_artifact.JIT_GENERATION_VERSION,
    )
    monkeypatch.setattr(
        host_artifact.symmetrix, "MACEKokkosFloat", lambda path: evaluator
    )
    monkeypatch.setattr(
        host_artifact,
        "jit_r1_host_plugin_metadata",
        lambda contract, precision: {
            "abi": "abi-a",
            "abi_version": 2,
            "artifact_id": "artifact-a",
            "contract_fingerprint": "sha256:" + "1" * 64,
            "semantic_fingerprint": "sha256:" + "2" * 64,
            "structure_fingerprint": "sha256:" + "3" * 64,
        },
    )
    monkeypatch.setattr(
        host_artifact,
        "render_jit_r1_host_plugin",
        lambda contract, precision: "host source",
    )
    monkeypatch.setattr(host_artifact, "_host_environment", lambda: {"backend": "host"})
    monkeypatch.setattr(
        host_artifact,
        "native_source_content_sha256",
        lambda native_module: "a" * 64,
    )

    def prepare(source, **arguments):
        return SimpleNamespace(
            status="built",
            available=True,
            cache_key="cache-a",
            artifact_path=artifact,
            manifest_path=tmp_path / "manifest.json",
            manifest={"key_inputs": {"fixture": "host"}},
            diagnostics=(),
            reason=None,
        )

    monkeypatch.setattr(host_artifact, "prepare_jit_artifact", prepare)
    calls = []

    def prepare_operators(prepared_evaluator, **arguments):
        calls.append(arguments)
        return operator_records, (
            "stage=M0 schedule=chunk32: origin=runtime status=compiled",
        )

    monkeypatch.setattr(
        host_artifact,
        "prepare_low_memory_operator_modules",
        prepare_operators,
    )

    result = host_artifact.prepare_jit_host_artifact(
        _model(tmp_path),
        precision="float32",
        cache_root=tmp_path / "cache",
        host_target="native",
        include_low_memory_operators=True,
    )

    assert calls[0]["backend"] == "host"
    assert calls[0]["precision"] == "float32"
    assert calls[0]["prefer_host_m0_plugin"] is True
    assert calls[0]["source_content_sha256"] == "a" * 64
    assert calls[0]["target"] == {"host_target": "native"}
    assert calls[0]["cache_root"] == tmp_path / "cache"
    assert result.operator_modules == operator_records
    assert result.as_dict()["operator_modules"] == operator_records


def test_prepare_host_artifact_cli_lammps_arguments(monkeypatch, capsys, tmp_path):
    r1_artifact = tmp_path / "r1 host plugin.so"
    m0_artifact = tmp_path / "m0 host plugin.so"
    r0_artifact = tmp_path / "r0 host plugin.so"
    result = SimpleNamespace(
        artifact_path=str(r1_artifact),
        operator_modules={
            "M0": {
                "implementation": "host_plugin",
                "artifact_path": str(m0_artifact),
                "schedule": "chunk32",
            },
            "R0": {
                "implementation": "generated",
                "backend": "host",
                "artifact_origin": "cache",
                "artifact_path": str(r0_artifact),
            },
        },
    )
    calls = []
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        artifact_cli,
        "prepare_jit_host_artifact",
        lambda *args, **kwargs: calls.append(kwargs) or result,
    )

    status = artifact_cli.main(
        ["--model", "model.json", "--precision", "float32", "--lammps-arguments"]
    )

    captured = capsys.readouterr()
    assert status == 0
    assert calls[0]["include_low_memory_operators"] is True
    assert captured.out == (
        f'jit_host_artifact "{r1_artifact}" '
        f'jit_m0_device_artifact "{m0_artifact}" '
        "jit_m0_device_schedule chunk32 "
        f'jit_r0_device_artifact "{r0_artifact}"\n'
    )
    assert captured.err == ""


def test_prepare_host_artifact_cli_lammps_arguments_omits_absent_operators(
    monkeypatch, capsys, tmp_path
):
    result = SimpleNamespace(artifact_path=str(tmp_path / "r1.so"), operator_modules={})
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        artifact_cli, "prepare_jit_host_artifact", lambda *args, **kwargs: result
    )

    status = artifact_cli.main(
        ["--model", "model.json", "--precision", "float32", "--lammps-arguments"]
    )

    assert status == 0
    assert capsys.readouterr().out == (f"jit_host_artifact {tmp_path / 'r1.so'}\n")


def test_prepare_host_artifact_cli_lammps_arguments_omits_absent_r1_artifact(
    monkeypatch, capsys, tmp_path
):
    """A one-interaction result carries operators only and names them alone."""

    m0_artifact = tmp_path / "m0.so"
    r0_artifact = tmp_path / "r0.so"
    result = SimpleNamespace(
        artifact_path=Path(),
        operator_modules={
            "M0": {
                "implementation": "host_plugin",
                "artifact_path": str(m0_artifact),
                "schedule": "chunk32",
            },
            "R0": {
                "implementation": "generated",
                "backend": "host",
                "artifact_path": str(r0_artifact),
            },
        },
    )
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        artifact_cli, "prepare_jit_host_artifact", lambda *args, **kwargs: result
    )

    status = artifact_cli.main(
        ["--model", "model.json", "--precision", "float32", "--lammps-arguments"]
    )

    captured = capsys.readouterr()
    assert status == 0
    assert captured.out == (
        f"jit_m0_device_artifact {m0_artifact} "
        "jit_m0_device_schedule chunk32 "
        f"jit_r0_device_artifact {r0_artifact}\n"
    )
    assert "jit_host_artifact" not in captured.out


def test_prepare_host_artifact_cli_path_only_refuses_an_operator_only_result(
    monkeypatch, capsys
):
    result = SimpleNamespace(artifact_path=Path(), operator_modules={"M0": {}})
    monkeypatch.setattr(
        artifact_cli.native_symmetrix, "_kokkos_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        artifact_cli, "prepare_jit_host_artifact", lambda *args, **kwargs: result
    )

    status = artifact_cli.main(
        ["--model", "model.json", "--precision", "float32", "--path-only"]
    )

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload["status"] == "error"
    assert payload["available"] is False
    assert payload["reason"] == (
        "a one-interaction model prepares no R1 artifact path; use "
        "--lammps-arguments for its operator-only pair-style fragment"
    )


def test_prepare_host_artifact_cli_lammps_arguments_rejects_multiple_precisions():
    with pytest.raises(SystemExit, match="2"):
        artifact_cli.main(
            [
                "--model",
                "model.json",
                "--precision",
                "float32",
                "--precision",
                "float64",
                "--lammps-arguments",
            ]
        )


def test_pair_symmetrix_exposes_explicit_host_artifact_loader():
    repository = Path(__file__).resolve().parents[2]
    source = (repository / "pair_symmetrix/pair_symmetrix_mace_kokkos.cpp").read_text()
    header = (repository / "pair_symmetrix/pair_symmetrix_mace_kokkos.h").read_text()

    assert 'token == "jit_host_artifact"' in source
    assert "mace->load_jit_host_plugin(jit_host_artifact)" in source
    assert "mace->jit_host_plugin_ready()" in source
    assert "std::string jit_host_artifact" in header
