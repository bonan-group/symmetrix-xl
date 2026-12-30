import importlib.util
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

_SYMMETRIX_TESTS = Path(__file__).resolve().parents[2] / "symmetrix" / "test"
_R1_CONTRACT = (
    _SYMMETRIX_TESTS
    / "data"
    / "execution_contracts"
    / "jit_r1_mace_off23_small_contract.json"
)


# Hacky, prevents bad exit due that doesn't seem directly related to the tests
def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0:
        os._exit(0)


@pytest.fixture(scope="module")
def prepare_host_r1(tmp_path_factory):
    from symmetrix.mace_jit_host_artifact import prepare_jit_host_artifact

    cache = tmp_path_factory.mktemp("pair-r1-jit")

    @lru_cache(maxsize=None)
    def prepare(model, precision):
        result = prepare_jit_host_artifact(model, precision=precision, cache_root=cache)
        assert result.artifact_path.is_file()
        return result.artifact_path

    return prepare


@pytest.fixture(scope="session")
def prepare_direct_r1(tmp_path_factory):
    """Return a pair_style argument matching the requested Kokkos execution space."""
    jit_cache = tmp_path_factory.mktemp("direct-compact-jit")
    device = os.environ.get("SYMMETRIX_BACKEND", "cpu").startswith(
        ("cuda", "hip", "rocm", "dtk")
    )

    @lru_cache(maxsize=None)
    def prepare(path, precision, *, host=False):
        target = "device" if device and not host else "host"
        env = {**os.environ, "SYMMETRIX_JIT_CACHE": str(jit_cache)}
        if host:
            env["SYMMETRIX_BACKEND"] = "cpu"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                f"symmetrix.cli.prepare_jit_{target}_artifact",
                "--model",
                str(path),
                "--precision",
                precision,
                "--path-only",
                "--cache-root",
                str(jit_cache),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
            env=env,
        )
        assert completed.returncode == 0, completed.stderr
        artifact = Path(completed.stdout.strip().splitlines()[-1])
        assert artifact.is_file(), completed.stdout
        return f"jit_{target}_artifact {artifact}"

    return prepare


@pytest.fixture(scope="session")
def direct_compact_model(tmp_path_factory, prepare_direct_r1):
    """Generated compact models for the direct route, by atomic numbers.

    ``direct_compact_model((1, 8))`` writes a two-layer MACE with the public
    MACE-OFF23 small R1 layout and generated weights for those elements, and
    returns the model path and the float64 artifact option.
    """
    helper = _SYMMETRIX_TESTS / "compact_r1_model.py"
    if not helper.is_file() or not _R1_CONTRACT.is_file():
        pytest.skip(f"the compact R1 test model helper is missing: {helper}")
    spec = importlib.util.spec_from_file_location("compact_r1_model", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contract = json.loads(_R1_CONTRACT.read_text())
    built = {}

    def build(atomic_numbers):
        key = tuple(atomic_numbers)
        if key not in built:
            model = module.foundation_r1_test_model(contract, atomic_numbers=key)
            path = tmp_path_factory.mktemp("direct-compact") / "compact-mace.json"
            path.write_text(json.dumps(model, separators=(",", ":")))
            built[key] = (path, prepare_direct_r1(path, "float64"))
        return built[key]

    return build
