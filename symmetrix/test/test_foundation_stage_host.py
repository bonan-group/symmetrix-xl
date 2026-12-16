"""Host-target foundation stage artifacts: render, compile, and execute.

The host target shares the CUDA staged pipeline's swap mechanism: the same
stage registry, variant, identity symbols, and packet ABI produce a host
shared library instead of a cubin. These tests prove the readout host stage
end to end on CPU: render, compile through the JIT host cache, and execute
against a NumPy reference of the readout math.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from foundation_stage_test_utils import (
    _assert_pipeline_field_match,
    _open_pipeline_session,
    _pipeline_capture_model,
    _require_pipeline_cursor,
    _water_atoms,
    enable_foundation_pipeline,
)
from symmetrix.foundation_pipeline_stages import (
    HOST_STAGE_VARIANTS,
    render_foundation_pipeline_stage,
)

STAGES_TEST = Path(__file__).resolve().parent / "test_foundation_pipeline_stages.py"
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "source" / "symmetrix"

NODES = 5
TYPES = 2
CHANNELS = 128
HIDDEN = 16


@pytest.fixture(scope="module")
def readout_model():
    import sys

    if str(STAGES_TEST.parent) not in sys.path:
        sys.path.insert(0, str(STAGES_TEST.parent))
    from test_foundation_pipeline_stages import _compact_model

    return _compact_model()


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    output = tmp_path_factory.mktemp("foundation-host-model") / "compact.json"
    output.write_text(
        json.dumps(_pipeline_capture_model(), separators=(",", ":")), encoding="utf-8"
    )
    return output


def _render_host_readout(readout_model):
    return render_foundation_pipeline_stage(
        readout_model,
        "readout",
        variant="baseline",
        artifact_id="readout:baseline",
        stage_fingerprint="host-render-check",
        target="host",
    )


def test_host_readout_render_uses_c_linkage_and_uniform_entry(readout_model):
    source = _render_host_readout(readout_model)
    assert 'extern "C" void symmetrix_foundation_stage_launch_v1(' in source
    assert 'extern "C" char symmetrix_foundation_stage_descriptor_v1[]' in source
    assert 'symmetrix_operator_target_v1[] = "host"' in source
    assert "__global__" not in source
    assert "__device__" not in source
    assert "__shared__" not in source
    descriptor = json.loads(
        source.split("symmetrix_foundation_stage_descriptor_v1[] = ", 1)[1]
        .split(";\n", 1)[0]
        .strip('"')
        .replace('\\"', '"')
    )
    assert descriptor["stage"] == "readout"
    assert descriptor["variant"] == "baseline"


def test_host_target_supports_all_stages_baseline_only(readout_model):
    """All nine stages render for the host target at the baseline variant.

    Device-optimized variants (warp/packing/fp32 accumulation) have no host
    bodies and must be rejected so a host bundle never claims them.
    """
    from symmetrix.foundation_pipeline_stages import STAGE_ORDER

    for stage in STAGE_ORDER:
        source = render_foundation_pipeline_stage(
            readout_model,
            stage,
            variant="baseline",
            artifact_id=f"{stage}:baseline",
            target="host",
        )
        assert "symmetrix_foundation_stage_launch_v1" in source
    with pytest.raises(ValueError, match="host stage target"):
        render_foundation_pipeline_stage(
            readout_model,
            "r1_reverse",
            variant="packed_edge",
            artifact_id="r1_reverse:packed_edge",
            target="host",
        )


def test_host_readout_artifact_compiles_and_executes(readout_model, tmp_path):
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_stage_artifact,
    )

    record = prepare_foundation_stage_artifact(
        None,
        readout_model,
        "readout",
        variant="baseline",
        target="host",
        cache_root=tmp_path / "cache",
    )
    assert record["target"] == "host"
    assert record["stage"] == "readout"
    assert "so_sha256" in record and "cubin_sha256" not in record
    library = Path(record["path"])
    assert library.suffix == ".so" and library.is_file()

    rng = np.random.default_rng(20261115)
    m0 = rng.standard_normal((NODES, CHANNELS)).astype(np.float32)
    m1 = rng.standard_normal((NODES, CHANNELS)).astype(np.float32)
    readout_m0 = rng.standard_normal((TYPES, CHANNELS)).astype(np.float32)
    readout_m1 = rng.standard_normal((HIDDEN, CHANNELS)).astype(np.float32)
    readout_hidden_m0 = rng.standard_normal((TYPES, HIDDEN, CHANNELS)).astype(
        np.float32
    )
    readout_bias = rng.standard_normal(HIDDEN)
    readout_last = rng.standard_normal(HIDDEN)
    atomic_energies = rng.standard_normal(TYPES)
    readout_scale = 0.7
    row_to_node = np.arange(NODES, dtype=np.int32)
    node_types = np.asarray([0, 1, 0, 1, 0], dtype=np.int32)

    arrays = tmp_path / "arrays.bin"
    with arrays.open("wb") as handle:
        for value in (
            m0,
            m1,
            readout_m0,
            readout_m1,
            readout_hidden_m0,
            readout_bias,
            readout_last,
            atomic_energies,
            row_to_node,
            node_types,
        ):
            handle.write(np.ascontiguousarray(value).tobytes())

    output = tmp_path / "output.txt"
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        _DRIVER_SOURCE.replace("ARRAYS_BYTES", str(arrays.stat().st_size))
    )
    executable = tmp_path / "driver"
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler, "a host C++ compiler is required"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            str(driver),
            "-I",
            str(SOURCE_ROOT),
            str(library),
            "-Wl,-rpath," + str(library.parent),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(executable), str(arrays), str(output)], check=True, capture_output=True
    )

    values = np.loadtxt(output)
    node_energies = values[:NODES]
    m1_adj = values[NODES : NODES + NODES * CHANNELS].reshape(NODES, CHANNELS)
    m0_scalar_adj = values[NODES + NODES * CHANNELS :].reshape(NODES, CHANNELS)

    expected_energies = np.zeros(NODES)
    expected_m1_adj = np.zeros((NODES, CHANNELS), dtype=np.float32)
    expected_scalar_adj = np.zeros((NODES, CHANNELS), dtype=np.float32)
    for row in range(NODES):
        node = int(row_to_node[row])
        species = int(node_types[node])
        contributions = readout_m0[species].astype(np.float64) * m0[row]
        energy = float(np.sum(contributions))
        derivatives = np.zeros(HIDDEN)
        for hidden in range(HIDDEN):
            preactivation = (
                float(
                    np.sum(
                        readout_m1[hidden].astype(np.float64) * m1[row]
                        + readout_hidden_m0[species, hidden].astype(np.float64)
                        * m0[row],
                    )
                )
                + readout_bias[hidden]
            )
            sigmoid = 1.0 / (1.0 + np.exp(-preactivation))
            weight = readout_scale * readout_last[hidden]
            energy += weight * preactivation * sigmoid
            derivatives[hidden] = (
                weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid))
            )
        expected_energies[node] += energy + atomic_energies[species]
        expected_m1_adj[row] = (derivatives @ readout_m1.astype(np.float64)).astype(
            np.float32
        )
        expected_scalar_adj[row] = (
            readout_m0[species].astype(np.float64)
            + derivatives @ readout_hidden_m0[species].astype(np.float64)
        ).astype(np.float32)

    np.testing.assert_allclose(node_energies, expected_energies, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m1_adj, expected_m1_adj, rtol=0, atol=1e-5)
    np.testing.assert_allclose(m0_scalar_adj, expected_scalar_adj, rtol=0, atol=1e-5)


@pytest.mark.parametrize("channels", [32, 128])
def test_single_layer_host_readout_executes_h1_forward_and_reverse(channels, tmp_path):
    from test_single_layer_foundation_pipeline import _canonical_single_layer_model
    from test_foundation_pipeline_stages import _expanded_m1
    from symmetrix.foundation_pipeline_contract import _fingerprint
    from symmetrix.foundation_pipeline_artifact import (
        prepare_foundation_stage_artifact,
    )

    model = _canonical_single_layer_model()
    m1_stage = model["foundation_pipeline"]["stages"]["M1"]
    m1_stage["value_count"] = 5
    m1_stage["products"] = [[4, 0, 1]]
    m1_stage["coefficients"] = [0.125]
    m1_stage["basis"] = [[0, 4, 1]]
    model["num_channels"] = channels
    model["foundation_pipeline"]["channels"] = channels
    model["compact_radial"]["networks"]["R0"]["shape"][-1] = 4 * channels
    for stage in model["foundation_pipeline"]["stages"].values():
        stage["weights"] = [
            [list(basis[:channels]) for basis in species]
            for species in stage["weights"]
        ]
        stage["fingerprint"] = _fingerprint(
            {key: value for key, value in stage.items() if key != "fingerprint"}
        )
    model["foundation_pipeline"]["fingerprint"] = _fingerprint(
        {
            key: value
            for key, value in model["foundation_pipeline"].items()
            if key != "fingerprint"
        }
    )
    model["M1_monomials"], model["M1_weights"] = _expanded_m1(
        m1_stage, species_count=2, channels=channels
    )
    record = prepare_foundation_stage_artifact(
        None,
        model,
        "readout",
        variant="baseline",
        target="host",
        cache_root=tmp_path / "cache",
    )
    library = Path(record["path"])
    rng = np.random.default_rng(20261126 + channels)
    nodes = 5
    types = 2
    hidden = 16
    m0 = rng.standard_normal((nodes, channels), dtype=np.float32)
    h1_components = rng.standard_normal((nodes, 4, channels), dtype=np.float32)
    h1 = np.empty(nodes * 4 * channels, dtype=np.float32)
    for row in range(nodes):
        for component in range(4):
            level = 0 if component == 0 else 1
            offset = (
                level * level * nodes * channels
                + (row * (2 * level + 1) + (component - level * level)) * channels
            )
            h1[offset : offset + channels] = h1_components[row, component]
    m1_weights = np.asarray(
        model["foundation_pipeline"]["stages"]["M1"]["weights"], dtype=np.float32
    )
    readout_m0 = rng.standard_normal((types, channels), dtype=np.float32)
    readout_m1 = rng.standard_normal((hidden, channels), dtype=np.float32)
    readout_hidden_m0 = rng.standard_normal((types, hidden, channels), dtype=np.float32)
    readout_bias = rng.standard_normal(hidden)
    readout_last = rng.standard_normal(hidden)
    atomic_energies = rng.standard_normal(types)
    row_to_node = np.arange(nodes, dtype=np.int32)
    node_types = np.asarray([0, 1, 0, 1, 0], dtype=np.int32)
    arrays = tmp_path / "arrays.bin"
    with arrays.open("wb") as handle:
        for value in (
            m0,
            h1,
            m1_weights,
            readout_m0,
            readout_m1,
            readout_hidden_m0,
            readout_bias,
            readout_last,
            atomic_energies,
            row_to_node,
            node_types,
        ):
            handle.write(np.ascontiguousarray(value).tobytes())

    driver_source = _DRIVER_SOURCE.replace("ARRAYS_BYTES", str(arrays.stat().st_size))
    driver_source = driver_source.replace(
        "constexpr int channels = 128;", f"constexpr int channels = {channels};"
    )
    driver_source = driver_source.replace(
        "auto m1 = take_f32(nodes * channels);",
        "auto h1 = take_f32(nodes * 4 * channels);\n"
        "    auto m1_weights = take_f32(types * channels);",
    )
    driver_source = driver_source.replace(
        "packet.m1 = m1.data();",
        "packet.h1 = h1.data();\n    packet.m1_weights = m1_weights.data();",
    )
    driver_source = driver_source.replace("m1_adj", "h1_adj")
    driver_source = driver_source.replace(
        "std::vector<float> h1_adj(static_cast<std::size_t>(nodes) * channels, 0.0f);",
        "std::vector<float> h1_adj(static_cast<std::size_t>(nodes) * 4 * channels, 0.0f);",
    )
    driver_source = driver_source.replace(
        "std::vector<double> node_energies(nodes, 0.0);",
        "std::vector<double> node_energies(nodes, 0.25);",
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(driver_source)
    executable = tmp_path / "driver"
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler, "a host C++ compiler is required"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            str(driver),
            "-I",
            str(SOURCE_ROOT),
            str(library),
            "-Wl,-rpath," + str(library.parent),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
    )
    output = tmp_path / "output.txt"
    subprocess.run(
        [str(executable), str(arrays), str(output)], check=True, capture_output=True
    )
    values = np.loadtxt(output)
    node_energies = values[:nodes]
    h1_adj_flat = values[nodes : nodes + nodes * 4 * channels]
    h1_adj = np.empty((nodes, 4, channels), dtype=np.float32)
    for row in range(nodes):
        for component in range(4):
            level = 0 if component == 0 else 1
            offset = (
                level * level * nodes * channels
                + (row * (2 * level + 1) + (component - level * level)) * channels
            )
            h1_adj[row, component] = h1_adj_flat[offset : offset + channels]
    scalar_adj = values[nodes + nodes * 4 * channels :].reshape(nodes, channels)

    expected_energies = np.full(nodes, 0.25)
    expected_h1_adj = np.zeros((nodes, 4, channels), dtype=np.float32)
    expected_scalar_adj = np.zeros((nodes, channels), dtype=np.float32)
    for row in range(nodes):
        species = int(node_types[row])
        product = np.float32(0.125) * h1_components[row, 0] * h1_components[row, 1]
        m1 = product * m1_weights[species, 0]
        contributions = readout_m0[species].astype(np.float64) * m0[row]
        energy = float(np.sum(contributions))
        derivatives = np.zeros(hidden)
        for hidden_index in range(hidden):
            preactivation = (
                float(
                    np.sum(
                        readout_m1[hidden_index].astype(np.float64) * m1
                        + readout_hidden_m0[species, hidden_index].astype(np.float64)
                        * m0[row]
                    )
                )
                + readout_bias[hidden_index]
            )
            sigmoid = 1.0 / (1.0 + np.exp(-preactivation))
            weight = 0.7 * readout_last[hidden_index]
            energy += weight * preactivation * sigmoid
            derivatives[hidden_index] = (
                weight * sigmoid * (1.0 + preactivation * (1.0 - sigmoid))
            )
        expected_energies[row] += energy + atomic_energies[species]
        result_adj = (derivatives @ readout_m1.astype(np.float64)).astype(np.float32)
        product_adj = result_adj * m1_weights[species, 0]
        expected_h1_adj[row, 0] = (
            np.float32(0.125) * product_adj * h1_components[row, 1]
        )
        expected_h1_adj[row, 1] = (
            np.float32(0.125) * product_adj * h1_components[row, 0]
        )
        expected_scalar_adj[row] = (
            readout_m0[species].astype(np.float64)
            + derivatives @ readout_hidden_m0[species].astype(np.float64)
        ).astype(np.float32)

    np.testing.assert_allclose(node_energies, expected_energies, rtol=0, atol=1e-9)
    np.testing.assert_allclose(h1_adj, expected_h1_adj, rtol=0, atol=1e-5)
    np.testing.assert_allclose(scalar_adj, expected_scalar_adj, rtol=0, atol=1e-5)


_DRIVER_SOURCE = r"""
#include "foundation_pipeline_abi.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" void symmetrix_foundation_stage_launch_v1(
    const SymmetrixFoundationPipelineArgsV1*);

int main(int argc, char** argv)
{
    if (argc != 3) return 2;
    FILE* input = std::fopen(argv[1], "rb");
    if (!input) return 3;
    std::vector<unsigned char> bytes(ARRAYS_BYTES);
    if (std::fread(bytes.data(), 1, bytes.size(), input) != bytes.size()) return 4;
    std::fclose(input);
    const unsigned char* cursor = bytes.data();
    const auto take_f32 = [&cursor](std::size_t count) {
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy(cursor, cursor + 4, reinterpret_cast<unsigned char*>(&values[i]));
            cursor += 4;
        }
        return values;
    };
    const auto take_f64 = [&cursor](std::size_t count) {
        std::vector<double> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy(cursor, cursor + 8, reinterpret_cast<unsigned char*>(&values[i]));
            cursor += 8;
        }
        return values;
    };
    const auto take_i32 = [&cursor](std::size_t count) {
        std::vector<int> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy(cursor, cursor + 4, reinterpret_cast<unsigned char*>(&values[i]));
            cursor += 4;
        }
        return values;
    };
    constexpr int nodes = 5;
    constexpr int types = 2;
    constexpr int channels = 128;
    constexpr int hidden = 16;
    auto m0 = take_f32(nodes * channels);
    auto m1 = take_f32(nodes * channels);
    const auto readout_m0 = take_f32(types * channels);
    const auto readout_m1 = take_f32(hidden * channels);
    const auto readout_hidden_m0 = take_f32(types * hidden * channels);
    const auto readout_bias = take_f64(hidden);
    const auto readout_last = take_f64(hidden);
    const auto atomic_energies = take_f64(types);
    const auto row_to_node = take_i32(nodes);
    const auto node_types = take_i32(nodes);

    SymmetrixFoundationPipelineArgsV1 packet{};
    packet.nodes = nodes;
    packet.types = types;
    packet.active_types = types;
    // Version-7 tile window plus the slab origin: this driver launches one
    // whole-graph stage run, so the packet carries the full window and the
    // whole-graph slab origin; the readout packet has no edges, so the full
    // edge window is empty.
    packet.row_begin = 0;
    packet.row_count = nodes;
    packet.edge_begin = 0;
    packet.edge_count = 0;
    packet.slab_row_begin = 0;
    packet.slab_rows = nodes;
    packet.slab_edge_begin = 0;
    packet.row_to_node = row_to_node.data();
    packet.node_types = node_types.data();
    packet.m0 = m0.data();
    packet.m1 = m1.data();
    packet.readout_m0 = readout_m0.data();
    packet.readout_m1 = readout_m1.data();
    packet.readout_hidden_m0 = readout_hidden_m0.data();
    packet.readout_bias = readout_bias.data();
    packet.readout_last = readout_last.data();
    packet.readout_scale = 0.7;
    packet.atomic_energies = atomic_energies.data();
    std::vector<float> m1_adj(static_cast<std::size_t>(nodes) * channels, 0.0f);
    std::vector<float> m0_scalar_adj(static_cast<std::size_t>(nodes) * channels, 0.0f);
    std::vector<double> node_energies(nodes, 0.0);
    packet.m1_adj = m1_adj.data();
    packet.m0_scalar_adj = m0_scalar_adj.data();
    packet.node_energies = node_energies.data();

    symmetrix_foundation_stage_launch_v1(&packet);

    FILE* output = std::fopen(argv[2], "w");
    if (!output) return 5;
    for (int node = 0; node < nodes; ++node)
        std::fprintf(output, "%.17g\n", node_energies[node]);
    for (std::size_t i = 0; i < m1_adj.size(); ++i)
        std::fprintf(output, "%.9g\n", m1_adj[i]);
    for (std::size_t i = 0; i < m0_scalar_adj.size(); ++i)
        std::fprintf(output, "%.9g\n", m0_scalar_adj[i]);
    std::fclose(output);
    return 0;
}
"""


def _capture_structure_atoms():
    from ase import Atoms

    first = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    second = [[x, y, z + 4.7] for x, y, z in first]
    return Atoms(
        "O2H4",
        positions=first + second,
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def test_host_staged_pipeline_matches_direct_evaluation(tmp_path):
    """The full nine-stage host bundle reproduces the whole-model direct path.

    Loads all stage modules through the bundle path (auto host target) and
    evaluates through the direct staged pipeline; energies and forces must
    agree with the whole-model direct Kokkos evaluator at float32 scale.
    """
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix import Symmetrix

    model_path = tmp_path / "staged.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = _water_atoms()

    reference = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
    reference_energy = reference.get_potential_energy(atoms)
    reference_forces = np.array(reference.get_forces(atoms))
    reference.evaluator = None
    del reference

    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    enable_foundation_pipeline(staged, model_path)
    staged.configure_direct_jit()
    try:
        energy = staged.get_potential_energy(atoms)
        forces = np.array(staged.get_forces(atoms))
        report = staged.evaluator.foundation_pipeline_report
    finally:
        staged.evaluator = None
        del staged

    assert energy == pytest.approx(reference_energy, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(forces, reference_forces, rtol=1e-4, atol=1e-5)
    assert int(report["table_generation"]) >= 1
    assert int(report["stage_launch_count"]) == 9


def test_host_r1_variant_sessions_match_at_stage_checkpoints(tmp_path, monkeypatch):
    """Host ``eb_tiled`` and baseline stage modules agree at R1 checkpoints.

    ``compare_state`` requires a matching backend, so the removed
    CUDA-capture -> host replay cannot be expressed as one cross-target
    comparison.  This is the host-target replacement: the default host
    bundle (``eb_tiled`` R1 stages) and an otherwise identical baseline
    bundle are advanced together and their public ``state_array`` fields
    are compared at the former capture stages under the declared host
    policies.
    """
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix import symmetrix as native_symmetrix

    if native_symmetrix._kokkos_default_execution_space() not in ("OpenMP", "Serial"):
        pytest.skip("host stage parity requires a host Kokkos build")
    _require_pipeline_cursor()

    model_path = tmp_path / "staged-parity.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = _water_atoms()

    def cache(name):
        path = tmp_path / name
        path.mkdir(mode=0o700)
        return path

    reference = _open_pipeline_session(
        model_path,
        atoms,
        cache("default"),
        monkeypatch=monkeypatch,
        target="host",
    )
    development = _open_pipeline_session(
        model_path,
        atoms,
        cache("baseline"),
        monkeypatch=monkeypatch,
        target="host",
        variants={
            **HOST_STAGE_VARIANTS,
            "r1_forward": "baseline",
            "r1_reverse": "baseline",
        },
    )
    try:
        assert reference.artifact_info("r1_forward")["variant"] == "eb_tiled"
        assert reference.artifact_info("r1_reverse")["variant"] == "eb_tiled"
        assert development.artifact_info("r1_forward")["variant"] == "baseline"
        assert development.artifact_info("r1_reverse")["variant"] == "baseline"
        # Cross-variant floating-point outputs use explicit caller policies;
        # deterministic declarations remain the default when no override is
        # supplied, and integral metadata remains unconditionally exact.
        cross_variant_tolerances = {
            "phi1": {"atol": 1e-4, "rtol": 1e-3},
            "h1_adj": {"atol": 1e-4, "rtol": 1e-3},
            "directed_forces": {"atol": 1e-3, "rtol": 1e-4},
        }
        for checkpoint, field in (
            ("r1_forward", "phi1"),
            ("r1_reverse", "h1_adj"),
            ("r0_reverse", "directed_forces"),
        ):
            reference.run_until(checkpoint)
            development.run_until(checkpoint)
            _assert_pipeline_field_match(
                reference,
                development,
                field,
                output_tolerances=cross_variant_tolerances[field],
            )
    finally:
        reference.close()
        development.close()


def test_host_r1_deterministic_variant_matches_the_default_at_stage_checkpoints(
    tmp_path, monkeypatch
):
    """The opt-in ``deterministic`` host ``r1_reverse`` agrees with ``eb_tiled``.

    The deterministic body keeps the eb_tiled arithmetic and changes only the
    h1_adj scatter: a source-row CSR in ascending edge order, with no lock or
    atomic. It loads as ``r1_reverse`` variant ``deterministic`` with
    ``r1_forward`` unchanged, and its reverse fields match the default bundle
    under the cross-variant tolerances.
    """
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix import symmetrix as native_symmetrix

    if native_symmetrix._kokkos_default_execution_space() not in ("OpenMP", "Serial"):
        pytest.skip("host stage parity requires a host Kokkos build")
    _require_pipeline_cursor()

    model_path = tmp_path / "staged-deterministic.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    atoms = _water_atoms()

    def cache(name):
        path = tmp_path / name
        path.mkdir(mode=0o700)
        return path

    reference = _open_pipeline_session(
        model_path, atoms, cache("default"), monkeypatch=monkeypatch, target="host"
    )
    development = _open_pipeline_session(
        model_path,
        atoms,
        cache("deterministic"),
        monkeypatch=monkeypatch,
        target="host",
        variants={**HOST_STAGE_VARIANTS, "r1_reverse": "deterministic"},
    )
    try:
        assert reference.artifact_info("r1_reverse")["variant"] == "eb_tiled"
        assert development.artifact_info("r1_forward")["variant"] == "eb_tiled"
        assert development.artifact_info("r1_reverse")["variant"] == "deterministic"
        cross_variant_tolerances = {
            "h1_adj": {"atol": 1e-4, "rtol": 1e-3},
            "directed_forces": {"atol": 1e-3, "rtol": 1e-4},
        }
        for checkpoint, field in (
            ("r1_reverse", "h1_adj"),
            ("r0_reverse", "directed_forces"),
        ):
            reference.run_until(checkpoint)
            development.run_until(checkpoint)
            _assert_pipeline_field_match(
                reference,
                development,
                field,
                output_tolerances=cross_variant_tolerances[field],
            )
    finally:
        reference.close()
        development.close()


@pytest.mark.parametrize(
    ("hidden_irreps", "components"),
    [(None, 4), ("32x0e+32x1o+32x2e", 9)],
)
def test_host_single_layer_staged_pipeline_matches_direct_capacity(
    tmp_path, hidden_irreps, components
):
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix import Symmetrix
    from test_single_layer_foundation_pipeline import (
        _executable_single_layer_model,
        _extracted_single_layer_model,
    )

    model_data = (
        _executable_single_layer_model()
        if hidden_irreps is None
        else _extracted_single_layer_model(hidden_irreps)
    )
    assert (
        model_data["foundation_pipeline"]["stages"]["M0"]["output_components"]
        == components
    )
    model_path = tmp_path / "single-layer.json"
    model_path.write_text(json.dumps(model_data, separators=(",", ":")))
    atoms = _capture_structure_atoms()
    properties = ["energy", "energies", "forces", "stress"]
    reference = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _debug_execution_plan="mh0-direct-capacity-y-only",
    )
    reference.calculate(atoms, properties=properties)
    assert reference.execution_plan["selected_id"] == "mh0-direct-capacity-y-only"
    expected = {key: np.array(value) for key, value in reference.results.items()}
    reference.evaluator = None
    del reference

    staged = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    enable_foundation_pipeline(staged, model_path)
    staged.configure_direct_jit()
    try:
        for evaluation in range(2):
            staged.calculate(atoms, properties=properties)
            np.testing.assert_allclose(
                staged.results["energy"], expected["energy"], rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                staged.results["forces"], expected["forces"], rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                staged.results["stress"], expected["stress"], rtol=1e-4, atol=1e-6
            )
            assert int(
                staged.evaluator.foundation_pipeline_report["stage_launch_count"]
            ) == 5 * (evaluation + 1)
        report = staged.evaluator.foundation_pipeline_report
        fallback = staged.evaluator.factorized_fallback_evaluation_count
    finally:
        staged.evaluator = None
        del staged

    bundle = json.loads(report["bundle_manifest"])
    assert report["layout"] == "angular-slabs-single-layer-v1"
    assert set(bundle["stages"]) == {
        "r0_forward",
        "m0_forward",
        "readout",
        "m0_reverse",
        "r0_reverse",
    }
    assert int(report["stage_launch_count"]) == 10
    assert int(fallback) == 0


_HOST_DEFAULT_WORKER = r"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

from symmetrix import Symmetrix
from foundation_stage_test_utils import enable_foundation_pipeline

model_path, output_path = sys.argv[1:3]
properties = ["energy", "energies", "forces", "stress"]
atoms = Atoms(
    "OH2",
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    cell=[12.0, 12.0, 12.0],
    pbc=True,
)

reference = Symmetrix(model_path, dtype="float32", streamed_edges="direct")
reference.calculate(atoms, properties=properties)
reference_results = dict(reference.results)
reference.evaluator = None
del reference

staged = Symmetrix(
    model_path,
    dtype="float32",
    streamed_edges="direct",
    execution_profile="capacity",
    _defer_direct_jit=True,
)
prepared = enable_foundation_pipeline(staged, model_path)
staged.configure_direct_jit()
evaluator = staged.evaluator
cache_root = Path(os.environ["SYMMETRIX_JIT_CACHE"])


def stage_manifests():
    return sorted(str(path) for path in cache_root.rglob("manifest.json"))


manifests_before = stage_manifests()
staged.calculate(atoms, properties=properties)
first_results = dict(staged.results)
first_report = dict(evaluator.foundation_pipeline_report)
first_fallback = int(evaluator.factorized_fallback_evaluation_count)
manifests_after_first = stage_manifests()
# The warm second arm must not compile or fall back: only the nine stage
# launches of the next evaluation may move.
staged.calculate(
    atoms, properties=properties, system_changes=["positions"]
)
second_results = dict(staged.results)
second_report = dict(evaluator.foundation_pipeline_report)
second_fallback = int(evaluator.factorized_fallback_evaluation_count)
manifests_after_second = stage_manifests()
staged.evaluator = None
del staged

np.savez(
    output_path,
    reference_energy=np.asarray(reference_results["energy"], dtype=np.float64),
    reference_forces=np.asarray(reference_results["forces"]),
    reference_stress=np.asarray(reference_results["stress"]),
    staged_energy=np.asarray(first_results["energy"], dtype=np.float64),
    staged_forces=np.asarray(first_results["forces"]),
    staged_stress=np.asarray(first_results["stress"]),
    warm_energy=np.asarray(second_results["energy"], dtype=np.float64),
    warm_forces=np.asarray(second_results["forces"]),
    warm_stress=np.asarray(second_results["stress"]),
)
record = {
    "prepare_source": prepared.get("source"),
    "prepared_stages": sorted(prepared.get("stages", {})),
    "bundle": json.loads(second_report["bundle_manifest"]),
    "launch_first": int(first_report["stage_launch_count"]),
    "launch_second": int(second_report["stage_launch_count"]),
    "fallback_first": first_fallback,
    "fallback_second": second_fallback,
    "manifests": [
        len(manifests_before),
        len(manifests_after_first),
        len(manifests_after_second),
    ],
}
Path(output_path).with_suffix(".json").write_text(
    json.dumps(record, indent=2, sort_keys=True)
)
"""


def _assert_stage_outputs_parity(result, prefix):
    assert float(result[f"{prefix}_energy"]) == pytest.approx(
        float(result["reference_energy"]), rel=1e-5, abs=1e-6
    )
    np.testing.assert_allclose(
        result[f"{prefix}_forces"], result["reference_forces"], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        result[f"{prefix}_stress"], result["reference_stress"], rtol=1e-4, atol=1e-6
    )


def test_host_staged_pipeline_default_r1_eb_tiled_matches_direct_evaluation(
    tmp_path,
):
    """The default host bundle selects ``eb_tiled`` for both R1 stages.

    ``eb_tiled`` restructures both R1 stages around full-channel register
    tiles (harmonics and spline blocks staged once per edge) instead of the
    per-channel baseline walk. The recovery matrix measured the host pair at
    0.72862x the direct owner with numerical parity, so it is the promoted
    host default; the worker passes no ``stage_variants`` and must still load
    both R1 stages as ``eb_tiled`` with the other seven stages on
    ``baseline``. The first evaluation reproduces the whole-model direct
    evaluator at float32 scale, and the warm second arm adds exactly nine stage
    launches with no compile of a new stage manifest and zero fallback.
    """
    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix.foundation_pipeline_stages import STAGE_ORDER

    model_path = tmp_path / "staged-default.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))

    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(Path(__file__).resolve().parent),
            "SYMMETRIX_BACKEND": "cpu",
            "SYMMETRIX_JIT_CACHE": str(tmp_path / "jit-cache"),
        }
    )
    output_path = tmp_path / "default-parity.npz"
    subprocess.run(
        [
            sys.executable,
            "-c",
            _HOST_DEFAULT_WORKER,
            str(model_path),
            str(output_path),
        ],
        check=True,
        capture_output=True,
        env=environment,
    )
    result = np.load(output_path)
    record = json.loads(output_path.with_suffix(".json").read_text())
    bundle = record["bundle"]

    assert record["prepared_stages"] == sorted(STAGE_ORDER)
    assert sorted(bundle["stages"]) == sorted(STAGE_ORDER)
    variants = {stage: entry["variant"] for stage, entry in bundle["stages"].items()}
    assert variants["r1_forward"] == "eb_tiled"
    assert variants["r1_reverse"] == "eb_tiled"
    for stage in STAGE_ORDER:
        if stage not in {"r1_forward", "r1_reverse"}:
            assert variants[stage] == "baseline"
    assert bundle["stages"]["r1_forward"]["artifact_id"] == "r1_forward:eb_tiled"
    assert bundle["stages"]["r1_reverse"]["artifact_id"] == "r1_reverse:eb_tiled"
    assert record["fallback_first"] == 0
    assert record["fallback_second"] == 0
    assert record["launch_first"] == 9
    assert record["launch_second"] == 18
    manifests = record["manifests"]
    assert manifests[0] >= len(STAGE_ORDER)
    assert manifests[2] == manifests[1]

    _assert_stage_outputs_parity(result, "staged")
    _assert_stage_outputs_parity(result, "warm")


_THREAD_PARITY_WORKER = r"""
import sys

import numpy as np
from ase import Atoms

from symmetrix import Symmetrix
from foundation_stage_test_utils import enable_foundation_pipeline

model_path, output_path = sys.argv[1:3]
atoms = Atoms(
    "OH2",
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    cell=[12.0, 12.0, 12.0],
    pbc=True,
)
calc = Symmetrix(
    model_path,
    dtype="float32",
    streamed_edges="direct",
    execution_profile="capacity",
    _defer_direct_jit=True,
)
enable_foundation_pipeline(calc, model_path)
calc.configure_direct_jit()
props = ["energy", "energies", "forces", "stress"]
calc.calculate(atoms, properties=props)
calc.calculate(atoms, properties=props, system_changes=[])
np.savez(
    output_path,
    energy=np.asarray(calc.results["energy"], dtype=np.float64),
    energies=np.asarray(calc.results["energies"]),
    forces=np.asarray(calc.results["forces"]),
    stress=np.asarray(calc.results["stress"]),
)
calc.evaluator = None
del calc
"""


def _run_staged_thread_configuration(model_path, cache, threads, output_path):
    import os

    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(Path(__file__).resolve().parent),
            "SYMMETRIX_BACKEND": "cpu",
            "SYMMETRIX_JIT_CACHE": str(cache),
            "SYMMETRIX_JIT_POLICY": "required",
            "SYMMETRIX_HOST_WORKER_BLAS": "off",
            "OMP_NUM_THREADS": str(threads),
            "KOKKOS_NUM_THREADS": str(threads),
            "OMP_PROC_BIND": "false",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            _THREAD_PARITY_WORKER,
            str(model_path),
            str(output_path),
        ],
        check=True,
        capture_output=True,
        env=environment,
    )
    return np.load(output_path)


def test_host_staged_pipeline_kokkos_tile_thread_parity(tmp_path):
    """The multi-worker Kokkos tile GEMMs preserve reverse products.

    Disabling worker CBLAS at two Kokkos workers selects the Kokkos tile
    policy. Comparing against the one-worker whole-product path in fresh
    processes covers the transposed reverse weights, including stress.
    """
    pytest.importorskip("symmetrix.symmetrix")
    model_path = tmp_path / "staged-thread-parity.json"
    model_path.write_text(json.dumps(_pipeline_capture_model(), separators=(",", ":")))
    cache = tmp_path / "jit-cache"
    outputs = {
        threads: _run_staged_thread_configuration(
            model_path,
            cache,
            threads,
            tmp_path / f"results-{threads}.npz",
        )
        for threads in (1, 2)
    }
    for key, limit in (
        ("energy", 1e-7),
        ("energies", 1e-7),
        ("forces", 2e-6),
        ("stress", 2e-8),
    ):
        np.testing.assert_allclose(
            outputs[2][key],
            outputs[1][key],
            rtol=0,
            atol=limit,
            err_msg=key,
        )


def test_loaded_host_stage_rejects_retained_source_tamper(tmp_path, monkeypatch):
    """The production OperatorModule load path rejects a tampered source."""

    pytest.importorskip("symmetrix.symmetrix")
    from symmetrix import symmetrix as native_symmetrix

    if native_symmetrix._kokkos_default_execution_space() not in ("OpenMP", "Serial"):
        pytest.skip("retained host source admission requires a host Kokkos build")

    from foundation_stage_test_utils import enable_foundation_pipeline
    from symmetrix import Symmetrix

    model_path = tmp_path / "staged.json"
    model_path.write_text(
        json.dumps(_pipeline_capture_model(), separators=(",", ":")),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMMETRIX_JIT_CACHE", str(tmp_path / "cache"))
    calculator = Symmetrix(
        model_path,
        dtype="float32",
        streamed_edges="direct",
        execution_profile="capacity",
        _defer_direct_jit=True,
    )
    prepared = enable_foundation_pipeline(calculator, model_path)
    calculator.configure_direct_jit()
    evaluator = calculator.evaluator
    try:
        record = prepared["stages"]["readout"]
        artifact = Path(record["path"])
        source_path = artifact.parent / "plugin.cpp"
        source = source_path.read_text(encoding="utf-8")
        marker = "// SYMMETRIX_STAGE_METADATA_BEGIN"
        assert marker in source
        source_path.write_text(
            source.replace(marker, "// retained source tamper\n" + marker, 1),
            encoding="utf-8",
        )
        before = artifact.read_bytes()

        with pytest.raises(
            RuntimeError, match="source identity|stored source|JIT cached source"
        ):
            evaluator._load_foundation_stage_host_module(record)
        # Rejection happens in the retained-source admission check, before
        # dlopen and before the artifact is mutated.
        assert artifact.read_bytes() == before
    finally:
        calculator.evaluator = None
        del calculator


def test_make_evaluator_constructs_direct_without_a_reference_pass(model_path):
    from symmetrix.pipeline_artifacts import load_model, make_evaluator, resolve_route

    path, model_data = load_model(model_path)
    route = resolve_route(model_data)
    handle = make_evaluator(
        path, model_data, route, target="host", precision="float32", cache_root=None
    )
    assert handle.evaluator.streamed_edges_mode == "direct"
    assert handle.calculator.streamed_edges_requested == "direct"
