"""MH1 native stage-launch binding: byte-identical to the ctypes walk (M5 T1).

The native loader resolves and holds every MH1 stage artifact's single entry
point (``OperatorModule::mh1_stage_entry``); the production walk reaches the
same artifacts through Python ``ctypes``. This module is the binding's gate:
for every one of the seventeen artifact families (and the node-program
forward artifact's Ruling-40 up interlude) it launches the loaded bundle
module through ``OperatorModule::launch_mh1_stage`` and through the ctypes
path on identical inputs, and asserts the outputs are byte-identical.

The two arms share the inputs by construction: the launchers are the existing
parity families' own ctypes launchers (they build the ABI struct and the
fixture tensors), and the native arm receives the exact struct bytes the
ctypes arm passes to the shared object. Same module, same fixtures, same
kernel - any difference is a marshalling or dispatch bug, so the comparison
is exact bytes, never a tolerance.

Host-only by design: the host artifacts export plain C entries taking the
launch struct by pointer; the device mirrors take the structs by value and
belong to a later milestone. The module skips on a non-host backend.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_DIRECTORY = Path(__file__).resolve().parent

QUALIFIED_SHAPE = (8, 4, 8, 2, [7, 9])

ARTIFACT_STAGES = (
    "r0_forward",
    "r1_forward",
    "r0_reverse",
    "r1_reverse",
    "m0_forward",
    "m1_forward",
    "m0_reverse",
    "m1_reverse",
    "c0_forward",
    "c1_forward",
    "c0_reverse",
    "c1_reverse",
    "h0_forward",
    "h1_forward",
    "h0_reverse",
    "h1_reverse",
    "readout",
)

# Layer 0 gathers its up rows from the M2.1 table; only layer 1 has an interlude.
INTERLUDE_STAGES = ("h1_forward",)


def _native():
    import symmetrix

    return symmetrix


def _mace():
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    from test_mh1 import mace_import_error

    if mace_import_error is not None:
        pytest.skip(f"mace-torch is not available: {mace_import_error}")


def _module(name):
    if str(TEST_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TEST_DIRECTORY))
    return importlib.import_module(name)


def _backend():
    return str(_native()._backend_build_info()["backend"])


# --------------------------------------------------------------------------
# Fixtures: one qualified model, one loaded native bundle, per-family inputs
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qualified(tmp_path_factory):
    _mace()
    from test_mh1 import _make_generalized_mh1

    _, data = _make_generalized_mh1(QUALIFIED_SHAPE)
    directory = tmp_path_factory.mktemp("mh1-native-launch")
    path = directory / "qualified.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data, path


@pytest.fixture(scope="module")
def native_bundle(qualified, tmp_path_factory):
    """Prepare the host bundle once, then load it into one evaluator."""

    if _backend() != "cpu":
        pytest.skip("MH1 host stage launch requires the host (CPU) backend")
    data, model_path = qualified
    from mh1_stage_set_utils import prepare_mh1_stage_set

    symmetrix = _native()
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    directory = tmp_path_factory.mktemp("mh1-native-launch-bundle")
    cache_root = directory / "cache"
    cache_root.mkdir()
    cache_root.chmod(0o700)
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    resolved = prepare_mh1_stage_set(
        data,
        target="host",
        cache_root=str(cache_root),
        evaluator=evaluator,
    )
    # The independent ctypes arm consumes the same verified records the
    # production loader just admitted.
    manifest = resolved["bundle"]
    assert evaluator.mh1_pipeline_bundle_ready
    assert evaluator.mh1_pipeline_module_count == len(ARTIFACT_STAGES)
    holder = {"evaluator": evaluator, "manifest": manifest}
    yield holder
    # Kokkos cannot finalize while an evaluator is alive; the fixture cache
    # keeps the yielded value alive through teardown, so the holder is the
    # only reference left to clear.
    holder.clear()


def _pair_spline_tables(model_path, radial):
    """The fitted spans the radial fixtures consume (Ruling 20).

    Read from a dedicated whole-module evaluator after one evaluation on the
    two-species graph, exactly like the radial parity suite's oracle binding;
    the evaluator is released before the fixtures hand the tables on.
    """

    symmetrix = _native()
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(model_path))
    evaluator.set_streamed_edges("direct")
    evaluator.compute_node_energies_forces(*radial._two_species_graph())
    tables = evaluator.mh1_pair_spline_fixture_tables()
    del evaluator
    for layer in (0, 1):
        tables["layers"][layer]["_coefficients"] = np.asarray(
            tables["layers"][layer]["coefficients"], dtype=np.float32
        )
    return tables


@pytest.fixture(scope="module")
def radial_setup(qualified):
    radial = _module("test_mh1_radial_stage_parity")
    data, model_path = qualified
    tables = _pair_spline_tables(model_path, radial)
    return {
        "interactions": [
            radial._radial_render_payload(data, layer)["interaction"]
            for layer in (0, 1)
        ],
        "tables": tables,
        "type_count": len(tables["global_types"]),
    }


@pytest.fixture(scope="module")
def message_setup(qualified):
    message = _module("test_mh1_message_stage_parity")
    data, _ = qualified
    return {
        "interactions": [
            message._message_render_payload(data, layer)["interaction"]
            for layer in (0, 1)
        ],
    }


@pytest.fixture(scope="module")
def conditioning_setup(qualified):
    conditioning = _module("test_mh1_conditioning_stage_parity")
    data, _ = qualified
    return {"nets": [conditioning._nets_of(data, layer) for layer in (0, 1)]}


@pytest.fixture(scope="module")
def node_program_setup(qualified):
    node_program = _module("test_mh1_node_program_stage_parity")
    data, _ = qualified
    return {"packs": [node_program._node_layers_of(data, layer) for layer in (0, 1)]}


@pytest.fixture(scope="module")
def readout_setup(qualified):
    readout = _module("test_mh1_readout_stage_parity")
    data, _ = qualified
    return {"pack": readout._readout_pack(data)}


# --------------------------------------------------------------------------
# Native dispatch proxy: the same call sites, routed into the evaluator
# --------------------------------------------------------------------------


def _address(value):
    if isinstance(value, ctypes.c_void_p):
        return int(value.value or 0)
    if isinstance(value, ctypes._SimpleCData):
        return int(value.value)
    if isinstance(value, ctypes._Pointer):
        return int(ctypes.cast(value, ctypes.c_void_p).value or 0)
    return int(value)


class _NativeEntry:
    """Stand-in for a ctypes function: replays the call on the native binding."""

    def __init__(self, evaluator, record, symbol):
        self._evaluator = evaluator
        self._record = record
        self._symbol = symbol
        self.argtypes = None
        self.restype = None

    def __call__(self, *arguments):
        if self._symbol.endswith("_up_interlude"):
            self._evaluator._launch_mh1_up_interlude_for_testing(
                self._record["stage"],
                _address(arguments[0]),
                _address(arguments[1]),
                _address(arguments[2]),
                _address(arguments[3]),
                _address(arguments[4]),
                _address(arguments[5]),
            )
            return
        blobs = []
        for argument in arguments:
            struct = getattr(argument, "_obj", None)
            if struct is None:
                raise AssertionError(
                    "native launch proxy expects ctypes.byref(struct) arguments"
                )
            blobs.append(
                ctypes.string_at(ctypes.addressof(struct), ctypes.sizeof(struct))
            )
        if not blobs or len(blobs) > 2:
            raise AssertionError(
                f"native launch proxy got {len(blobs)} struct arguments"
            )
        self._evaluator._launch_mh1_stage_for_testing(
            self._record["stage"],
            self._symbol,
            blobs[0],
            blobs[1] if len(blobs) > 1 else b"",
        )


class _NativeLibrary:
    def __init__(self, evaluator, record):
        self._evaluator = evaluator
        self._record = record

    def __getattr__(self, symbol):
        return _NativeEntry(self._evaluator, self._record, symbol)


def _record(manifest, stage):
    for entry in manifest["stages"]:
        if entry["stage"] == stage:
            return dict(entry)
    raise AssertionError(f"bundle manifest has no stage record for {stage!r}")


def _arrays(result):
    values = result if isinstance(result, tuple) else (result,)
    return tuple(value for value in values if isinstance(value, np.ndarray))


def _run_native(module, evaluator, record, thunk):
    original = module._library
    module._library = lambda ignored: _NativeLibrary(evaluator, record)
    try:
        return thunk()
    finally:
        module._library = original


def _assert_byte_identical(expected, actual, label):
    left = _arrays(expected)
    right = _arrays(actual)
    assert left, f"{label}: the ctypes arm produced no arrays"
    assert len(left) == len(
        right
    ), f"{label}: ctypes returned {len(left)} arrays, native {len(right)}"
    for index, (reference, candidate) in enumerate(zip(left, right, strict=True)):
        assert (
            reference.shape == candidate.shape
        ), f"{label}[{index}]: shape {candidate.shape} != {reference.shape}"
        assert reference.tobytes() == candidate.tobytes(), (
            f"{label}[{index}]: outputs are not byte-identical "
            f"({int(np.count_nonzero(reference != candidate))} of "
            f"{reference.size} elements differ)"
        )


# --------------------------------------------------------------------------
# Per-family launchers (the parity suites' own ctypes launch helpers)
# --------------------------------------------------------------------------


def _stage_case(stage, manifest, setups):
    """Return (parity module, ctypes-launch thunk) for one artifact stage."""

    record = _record(manifest, stage)
    if stage.startswith(("r0_", "r1_")):
        radial = _module("test_mh1_radial_stage_parity")
        interaction, tables, graph, tensors = radial._stage_case(
            setups["radial"], stage, 11
        )
        if stage.endswith("_forward"):
            return radial, lambda: radial._run_forward_stage(
                record, tables, graph, tensors
            )
        return radial, lambda: radial._run_reverse_stage(
            record, tables, graph, tensors, interaction
        )
    if stage.startswith("m"):
        message = _module("test_mh1_message_stage_parity")
        interaction, graph, tensors = message._stage_case(setups["message"], stage, 11)
        if stage.endswith("_forward"):
            return message, lambda: message._run_forward_stage(
                record, interaction, graph, tensors
            )
        return message, lambda: message._run_reverse_stage(
            record, interaction, graph, tensors
        )
    if stage.startswith("c"):
        conditioning = _module("test_mh1_conditioning_stage_parity")
        nets, graph, tensors = conditioning._stage_case(
            setups["conditioning"], stage, 11
        )
        if stage.endswith("_forward"):
            return conditioning, lambda: conditioning._run_forward_stage(
                record, nets, graph, tensors, apply_cutoff=True
            )
        return conditioning, lambda: conditioning._run_reverse_stage(
            record, nets, graph, tensors, apply_cutoff=True
        )
    if stage.startswith("h"):
        node_program = _module("test_mh1_node_program_stage_parity")
        pack, tensors = node_program._stage_case(setups["node_program"], stage, 11)
        if stage.endswith("_forward"):
            return node_program, lambda: node_program._run_forward_stage(
                record, pack, tensors
            )
        # The reverse consumes the forward artifact's retained `up` and seam
        # (`pre_gate`, `interaction_output`); one ctypes forward launch seeds
        # both arms with the same buffers.
        forward_record = _record(manifest, stage.replace("_reverse", "_forward"))
        forward = node_program._run_forward_stage(forward_record, pack, tensors)
        return node_program, lambda: node_program._run_reverse_stage(
            record, pack, tensors, forward[0], forward[2], forward[3]
        )
    assert stage == "readout"
    readout = _module("test_mh1_readout_stage_parity")
    tensors = readout._stage_case(setups["readout"], 11)
    return readout, lambda: readout._run_stage(
        record, setups["readout"]["pack"], tensors
    )


# --------------------------------------------------------------------------
# Gate: every family, exact bytes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ARTIFACT_STAGES)
def test_native_stage_launch_is_byte_identical(
    native_bundle,
    radial_setup,
    message_setup,
    conditioning_setup,
    node_program_setup,
    readout_setup,
    stage,
):
    evaluator = native_bundle["evaluator"]
    manifest = native_bundle["manifest"]
    setups = {
        "radial": radial_setup,
        "message": message_setup,
        "conditioning": conditioning_setup,
        "node_program": node_program_setup,
        "readout": readout_setup,
    }
    parity, thunk = _stage_case(stage, manifest, setups)
    ctypes_outputs = thunk()
    native_outputs = _run_native(parity, evaluator, _record(manifest, stage), thunk)
    _assert_byte_identical(ctypes_outputs, native_outputs, stage)
    # A second native launch on the same inputs is bit-stable too, so the
    # comparison above cannot hide a side effect of the first launch.
    repeat = _run_native(parity, evaluator, _record(manifest, stage), thunk)
    _assert_byte_identical(native_outputs, repeat, f"{stage} (repeat)")


@pytest.mark.parametrize("stage", INTERLUDE_STAGES)
def test_native_up_interlude_is_byte_identical(
    native_bundle, node_program_setup, stage
):
    evaluator = native_bundle["evaluator"]
    manifest = native_bundle["manifest"]
    walk = _module("symmetrix.mh1_pipeline_walk")
    node_program = _module("test_mh1_node_program_stage_parity")
    pack, tensors = node_program._stage_case(node_program_setup, stage, 11)
    record = _record(manifest, stage)

    def thunk():
        num_nodes = int(tensors["num_nodes"])
        h1_bias = np.zeros(
            int(pack["linears"]["linear_up"]["output_dimension"]),
            dtype=np.float32,
        )
        species = np.zeros(num_nodes, dtype=np.int32)
        return walk.launch_up_interlude(
            record,
            pack,
            tensors["layer_input"],
            tensors["parameters"],
            h1_bias,
            species,
        )

    ctypes_outputs = thunk()
    native_outputs = _run_native(walk, evaluator, record, thunk)
    _assert_byte_identical(ctypes_outputs, native_outputs, f"{stage} up interlude")


@pytest.mark.parametrize("missing", ["product_weights", "node_species"])
def test_reverse_launch_refuses_a_missing_tree_input(native_bundle, missing):
    """The direct native reverse entry requires the tree weights and species."""

    walk = _module("symmetrix.mh1_pipeline_walk")
    evaluator = native_bundle["evaluator"]
    args = walk._NodeProgramReverseArgsV1()
    args.struct_size = ctypes.sizeof(args)
    args.flags = 0
    args.num_nodes = 1
    args.layer = 0
    buffer = (ctypes.c_float * 64)()
    scalar = ctypes.cast(ctypes.addressof(buffer), ctypes.POINTER(ctypes.c_float))
    species_buffer = (ctypes.c_int32 * 4)()
    species = ctypes.cast(
        ctypes.addressof(species_buffer), ctypes.POINTER(ctypes.c_int32)
    )
    for field in (
        "up",
        "messages",
        "node_density",
        "layer_output_adjoint",
        "linear_parameters",
        "h0_residual",
        "previous_layer_adjoint",
        "message_adjoint",
        "up_adjoint",
        "density_adjoint",
        "pre_gate_row",
        "gated",
        "interaction_row",
        "pre_gate_adjoint",
        "gated_adjoint",
        "interaction_adjoint",
        "contracted_adjoint",
        "up_input_adjoint",
        "density_path_values",
        "retained_pre_gate",
        "retained_interaction_output",
        "prepared_reverse_weights",
    ):
        setattr(args, field, scalar)
    args.node_species = species
    args.product_weights = scalar
    args.h0_residual_width = 16
    if missing == "product_weights":
        args.product_weights = None
        message = "tree weights"
    else:
        args.node_species = None
        message = "species rows"
    raw = ctypes.string_at(ctypes.addressof(args), ctypes.sizeof(args))
    with pytest.raises(ValueError, match=message):
        evaluator._launch_mh1_stage_for_testing(
            "h0_reverse",
            "symmetrix_mh1_h0_reverse_unfactored",
            raw,
        )
