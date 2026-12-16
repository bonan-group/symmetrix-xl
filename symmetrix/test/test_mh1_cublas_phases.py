"""MH1 h-stage cuBLAS GEMM phases on FP32 sm_120 (master plan M1.2).

An armed h-stage GEMM phase carries phase kind 2 (a cuBLAS SGEMM) or kind 3
(a cuBLAS SGEMM followed by the artifact's ``<phase>_epilogue`` bias kernel).
Its SIMT kernel stays exported under the phase name as the in-artifact
reference; ``<phase>_bind_v1`` names the A, C and B fields of the launch
struct by byte offset, and ``<phase>_desc_v1`` carries the descriptors the
host executor reads once.

The cuBLAS arm computes ``path_weight * sum(a * b)`` while the SIMT reference
computes ``sum(a * (path_weight * b))`` with a different reduction order, so
the two arms agree to a reassociation tolerance, never bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

from symmetrix.mh1_pipeline_artifact import prepare_mh1_pipeline_stage_artifact
from symmetrix.mh1_pipeline_stages import get_stage_spec
from test_mh1_node_program_stage_parity import (
    NODE_PROGRAM_STAGES,
    _assert_close,
    _gather_lmajor,
    _linear_reverse,
    _mace,
    _native,
    _node_layers_of,
    _NodeProgramForwardArgsV1,
    _NodeProgramReverseArgsV1,
    _run_device_forward_pair,
    _run_device_reverse_pair,
    _reference_forward,
    _scatter_lmajor,
    _stage_case,
    device_node_records,  # noqa: F401  (pytest fixture)
    qualified_model,  # noqa: F401  (pytest fixture)
)

# FP32 descriptor body: 14 int32 fields and the path weight.
DESCRIPTOR_DTYPE = np.dtype([("fields", "<i4", (14,)), ("path_weight", "<f4")])
FIELDS = (
    "a_prefix",
    "a_width",
    "a_within",
    "c_prefix",
    "c_width",
    "c_within",
    "rows_per_node",
    "k",
    "n",
    "b_off",
    "accumulate",
    "bias_off",
    "finalize",
    "add_skip",
)

H0_FORWARD_SUFFIXES = (
    "gate",
    "linear_2_gemm",
    "product_contract",
)
H1_FORWARD_SUFFIXES = (
    "linear_1_gemm",
    "linear_res_gemm",
    "gate",
    "linear_2_gemm",
    "product_contract",
)


def _forward_suffixes(stage):
    return (
        H0_FORWARD_SUFFIXES if get_stage_spec(stage).layer == 0 else H1_FORWARD_SUFFIXES
    )


# (kind, A field, C field, B field) of every armed phase.
FORWARD_ARMED = {
    "linear_1_gemm": (2, "messages", "pre_gate", "linear_parameters"),
    "linear_res_gemm": (2, "up", "residual_output", "linear_parameters"),
    "linear_2_gemm": (3, "gated", "interaction_output", "linear_parameters"),
}
REVERSE_ARMED = {
    "linear_2_gemm": (
        2,
        "interaction_adjoint",
        "gated_adjoint",
        "prepared_reverse_weights",
    ),
    "linear_res_gemm": (
        2,
        "pre_gate_adjoint",
        "up_adjoint",
        "prepared_reverse_weights",
    ),
    "linear_1_gemm": (
        2,
        "pre_gate_adjoint",
        "message_adjoint",
        "prepared_reverse_weights",
    ),
    "linear_up_gemm": (
        2,
        "up_adjoint",
        "up_input_adjoint",
        "prepared_reverse_weights",
    ),
}

TOLERANCE = 2.0e-4


def _require_cuda():
    symmetrix = _native()
    if str(symmetrix._backend_build_info()["backend"]) != "cuda":
        pytest.skip("cuBLAS h-stage phases need a CUDA build")
    if not symmetrix._kokkos_is_initialized():
        symmetrix._init_kokkos()
    return symmetrix


def _armed(stage):
    return REVERSE_ARMED if stage.endswith("_reverse") else FORWARD_ARMED


def _args_type(stage):
    return (
        _NodeProgramReverseArgsV1
        if stage.endswith("_reverse")
        else _NodeProgramForwardArgsV1
    )


class _Module:
    """One cubin loaded through the driver for constant/function queries."""

    def __init__(self, record):
        from pathlib import Path

        from cuda.bindings import driver as cu

        self._cu = cu
        err, self.module = cu.cuModuleLoadData(Path(record["path"]).read_bytes())
        assert int(err) == 0, record["stage"]

    def constant(self, name, dtype, count=1):
        err, address, size = self._cu.cuModuleGetGlobal(self.module, name.encode())
        assert int(err) == 0, name
        assert size == np.dtype(dtype).itemsize * count, (name, size, count)
        values = np.empty(count, dtype=dtype)
        assert int(self._cu.cuMemcpyDtoH(values, address, size)[0]) == 0
        return values

    def has_function(self, name):
        err, _function = self._cu.cuModuleGetFunction(self.module, name.encode())
        return int(err) == 0

    def has_global(self, name):
        return int(self._cu.cuModuleGetGlobal(self.module, name.encode())[0]) == 0

    def close(self):
        assert int(self._cu.cuModuleUnload(self.module)[0]) == 0


def _phases(module, stage):
    stem = f"symmetrix_mh1_{stage}"
    count = int(module.constant(f"{stem}_phase_count_v1", np.int32)[0])
    kinds = module.constant(f"{stem}_phase_kind_v1", np.int32, count).tolist()
    names = [
        value.decode().rstrip("\0")
        for value in module.constant(f"{stem}_phase_names_v1", np.dtype("S64"), count)
    ]
    descriptors = module.constant(f"{stem}_phase_desc_count_v1", np.int32, count)
    return stem, list(zip(names, kinds, descriptors.tolist(), strict=True))


@pytest.fixture(scope="module")
def device_float64_records(qualified_model, tmp_path_factory):  # noqa: F811
    symmetrix = _require_cuda()
    _mace()
    data, path = qualified_model
    evaluator = symmetrix.MACENonlinearKokkosFloat(str(path))
    try:
        cache_root = tmp_path_factory.mktemp("mh1-cublas-fp64-cache")
        cache_root.chmod(0o700)
        return {
            stage: prepare_mh1_pipeline_stage_artifact(
                data,
                stage,
                target="sm_120",
                cache_root=str(cache_root),
                evaluator=evaluator,
                precision="float64",
            )
            for stage in NODE_PROGRAM_STAGES
        }
    finally:
        del evaluator


# --------------------------------------------------------------------------
# Rendered phase lists and exports
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_float32_sm120_routes_the_armed_gemms_to_cublas(
    device_node_records,
    stage,  # noqa: F811
):
    """Armed phases are kind 2/3 with a bind table and a kept SIMT reference."""
    module = _Module(device_node_records[stage])
    try:
        stem, phases = _phases(module, stage)
        names = [name for name, _kind, _count in phases]
        if stage.endswith("_forward"):
            assert tuple(names) == _forward_suffixes(stage)
        armed = _armed(stage)
        args_type = _args_type(stage)
        seen = set()
        for index, (suffix, kind, descriptor_count) in enumerate(phases):
            base = suffix.split("_wave", 1)[0]
            phase = f"{stem}_phase{index}_{suffix}"
            assert module.has_function(phase), phase
            if base not in armed:
                assert kind in (0, 1), (phase, kind)
                assert not module.has_global(f"{phase}_bind_v1"), phase
                continue
            seen.add(base)
            expected_kind, a_field, c_field, b_field = armed[base]
            if expected_kind == 3 and not np.any(
                np.frombuffer(
                    module.constant(
                        f"{phase}_desc_v1",
                        np.uint8,
                        descriptor_count * DESCRIPTOR_DTYPE.itemsize,
                    ).tobytes(),
                    dtype=DESCRIPTOR_DTYPE,
                )["fields"][:, FIELDS.index("finalize")]
            ):
                # A bias-free linear_2 wave is a plain cuBLAS product.
                expected_kind = 2
            assert kind == expected_kind, (phase, kind)
            bind = module.constant(f"{phase}_bind_v1", np.int32, 3).tolist()
            assert bind == [
                getattr(args_type, a_field).offset,
                getattr(args_type, c_field).offset,
                getattr(args_type, b_field).offset,
            ], phase
            descriptors = np.frombuffer(
                module.constant(
                    f"{phase}_desc_v1",
                    np.uint8,
                    descriptor_count * DESCRIPTOR_DTYPE.itemsize,
                ).tobytes(),
                dtype=DESCRIPTOR_DTYPE,
            )
            fields = {
                name: descriptors["fields"][:, column]
                for column, name in enumerate(FIELDS)
            }
            assert np.all(fields["add_skip"] == 0), phase
            assert np.all(fields["k"] > 0) and np.all(fields["n"] > 0), phase
            if kind == 2:
                assert np.all(fields["finalize"] == 0), phase
                assert not module.has_function(f"{phase}_epilogue"), phase
            else:
                assert np.any(fields["finalize"] == 1), phase
                assert np.all(fields["bias_off"][fields["finalize"] == 1] >= 0)
                assert module.has_function(f"{phase}_epilogue"), phase
        layer_zero = get_stage_spec(stage).layer == 0
        expected = set(armed)
        if layer_zero and stage.endswith("_forward"):
            # M2.1 removed the residual GEMM; M4 replaced linear_1 with the
            # radial-table contraction.
            expected -= {"linear_res_gemm", "linear_1_gemm"}
        if layer_zero and stage.endswith("_reverse"):
            # M2.4 fused the residual transpose into gate; M4 replaced
            # linear_1 with the radial-table adjoint contraction. Layer 0 has
            # no previous layer for linear_up.
            expected -= {"linear_res_gemm", "linear_up_gemm", "linear_1_gemm"}
        assert seen == expected, (stage, seen)
    finally:
        module.close()


def test_h1_forward_up_interlude_admits_mask_free_cublas_descriptors(
    device_node_records,  # noqa: F811
):
    """The composed H1_weights GEMM uses kind 2 without a launch-struct bind."""
    symmetrix = _require_cuda()
    module = _Module(device_node_records["h1_forward"])
    try:
        stem = "symmetrix_mh1_h1_forward_up_interlude"
        count = int(module.constant(f"{stem}_count_v1", np.int32)[0])
        assert count == 3
        names = [
            value.decode().rstrip("\0")
            for value in module.constant(f"{stem}_names_v1", np.dtype("S64"), count)
        ]
        kinds = module.constant(f"{stem}_kind_v1", np.int32, count).tolist()
        counts = module.constant(f"{stem}_desc_count_v1", np.int32, count).tolist()
        assert names == ["init", "gemm", "finalize"]
        assert kinds == [0, 2, 0]
        assert counts[0] == counts[2] == 0
        assert counts[1] > 0
        phase = f"{stem}_gemm"
        # Kind 2 keeps the same-named SIMT reference, but has no separate
        # device GEMM/epilogue or node-program launch-struct bind table.
        assert module.has_function(phase)
        assert not module.has_global(f"{phase}_bind_v1")
        assert not module.has_function(f"{phase}_epilogue")
        descriptors = np.frombuffer(
            module.constant(
                f"{phase}_desc_v1",
                np.uint8,
                counts[1] * DESCRIPTOR_DTYPE.itemsize,
            ).tobytes(),
            dtype=DESCRIPTOR_DTYPE,
        )
        symmetrix._mh1_cublas_validate_phase(descriptors.tobytes(), 2, phase)
        assert np.all(descriptors["fields"][:, FIELDS.index("finalize")] == 0)
        assert np.all(descriptors["fields"][:, FIELDS.index("add_skip")] == 0)
    finally:
        module.close()


@pytest.mark.parametrize("num_nodes", [1, 7, 13])
def test_h1_forward_up_interlude_cublas_matches_simt_and_reference(
    qualified_model,  # noqa: F811
    device_node_records,  # noqa: F811
    num_nodes,
):
    """The production interlude really constructs its executor and agrees
    with both the in-artifact SIMT route and the independent whole forward.
    """
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk

    record = device_node_records["h1_forward"]
    pack, tensors = _stage_case(_packs(qualified_model), "h1_forward", 211, num_nodes)
    up_width = int(pack["linears"]["linear_up"]["output_dimension"])
    results = {}
    for reference in (False, True):
        walker = Mh1DeviceWalk({"h1_forward": record}, gemm_reference=reference)
        try:
            layer_input = walker._alloc(tensors["layer_input"])
            parameters = walker._alloc(tensors["parameters"])
            up = walker._alloc(np.full(num_nodes * up_width, 777, np.float32))
            h1_bias = walker._alloc(tensors["h1_bias"])
            species = walker._alloc(tensors["node_species"])
            walker._launch_up_interlude(
                record,
                layer_input,
                parameters,
                h1_bias,
                species,
                up,
                num_nodes,
            )
            assert (walker._cublas is not None) != reference
            walker._sync()
            results[reference] = walker._copy_out(
                up, np.empty(num_nodes * up_width, dtype=np.float32)
            )
        finally:
            walker.close()
    expected = _reference_forward(pack, tensors)[0]
    _assert_close(results[False], expected, "up interlude cuBLAS/reference", TOLERANCE)
    _assert_close(results[True], expected, "up interlude SIMT/reference", TOLERANCE)
    _assert_close(results[False], results[True], "up interlude cuBLAS/SIMT", TOLERANCE)


@pytest.mark.parametrize("stage", NODE_PROGRAM_STAGES)
def test_float64_sm120_keeps_every_gemm_on_the_simt_arm(device_float64_records, stage):
    """FP64 is a textual rewrite of the same source with cuBLAS disarmed."""
    module = _Module(device_float64_records[stage])
    try:
        stem, phases = _phases(module, stage)
        if stage.endswith("_forward"):
            assert tuple(name for name, _kind, _count in phases) == _forward_suffixes(
                stage
            )
        for index, (suffix, kind, _count) in enumerate(phases):
            assert kind in (0, 1), (stage, suffix, kind)
            assert module.has_function(f"{stem}_phase{index}_{suffix}")
        if stage == "h1_forward":
            interlude = f"{stem}_up_interlude"
            count = int(module.constant(f"{interlude}_count_v1", np.int32)[0])
            assert module.constant(
                f"{interlude}_kind_v1", np.int32, count
            ).tolist() == [0, *([1] * (count - 2)), 0]
    finally:
        module.close()


def _admittable_descriptor():
    """One valid FP32 kind-2 descriptor: the admission gate's other input."""

    descriptor = np.zeros(1, dtype=DESCRIPTOR_DTYPE)
    descriptor["fields"][0] = [
        0,  # a_prefix
        8,  # a_width
        0,  # a_within
        0,  # c_prefix
        8,  # c_width
        0,  # c_within
        1,  # rows_per_node
        8,  # k
        8,  # n
        0,  # b_off
        0,  # accumulate
        -1,  # bias_off
        0,  # finalize
        0,  # add_skip
    ]
    return descriptor


def test_the_h1_forward_launch_tuple_is_the_rendered_phase_list():
    """The device walk's tuple and this file's copy are one contract."""
    from symmetrix.mh1_pipeline_device import _FORWARD_PHASE_SUFFIXES

    assert _FORWARD_PHASE_SUFFIXES[1] == H1_FORWARD_SUFFIXES
    assert "seam_finalize" not in H1_FORWARD_SUFFIXES


def test_the_h1_residual_gemm_admits_the_row_the_renderer_binds():
    """The armed forward table names `linear_res_gemm`'s own residual row.

    Layer 1's register gate adds the residual GEMM's row last, so that GEMM
    writes `residual_output` and never opens `pre_gate`; the closed armed
    table must name that field or the layer-1 forward artifact is refused at
    admission.
    """

    symmetrix = _native()
    descriptor = _admittable_descriptor()
    bind = [
        getattr(_NodeProgramForwardArgsV1, field).offset
        for field in ("up", "residual_output", "linear_parameters")
    ]
    symmetrix._mh1_cublas_admit_phase(
        False, "linear_res_gemm", 2, bind, 4, descriptor.tobytes()
    )
    stored = [
        getattr(_NodeProgramForwardArgsV1, field).offset
        for field in ("up", "pre_gate", "linear_parameters")
    ]
    with pytest.raises(ValueError, match="bind table does not name"):
        symmetrix._mh1_cublas_admit_phase(
            False, "linear_res_gemm", 2, stored, 4, descriptor.tobytes()
        )


# --------------------------------------------------------------------------
# cuBLAS arm vs the in-artifact SIMT reference
# --------------------------------------------------------------------------


@pytest.fixture
def simt_reference_walk(monkeypatch):
    """Build every Mh1DeviceWalk of one call with the SIMT reference arm."""
    import symmetrix.mh1_pipeline_device as device

    original = device.Mh1DeviceWalk

    def factory(enabled):
        class Walk(original):
            def __init__(self, records, **kwargs):
                kwargs.setdefault("gemm_reference", enabled)
                super().__init__(records, **kwargs)

        monkeypatch.setattr(device, "Mh1DeviceWalk", Walk)

    yield factory
    monkeypatch.setattr(device, "Mh1DeviceWalk", original)


def _packs(qualified_model):  # noqa: F811
    data, _path = qualified_model
    return {"packs": [_node_layers_of(data, layer) for layer in (0, 1)]}


@pytest.mark.parametrize("num_nodes", [1, 7, 13])
@pytest.mark.parametrize("stage", ["h0_forward", "h1_forward"])
def test_cublas_forward_matches_the_simt_reference(
    qualified_model,  # noqa: F811
    device_node_records,  # noqa: F811
    simt_reference_walk,
    stage,
    num_nodes,
):
    pack, tensors = _stage_case(_packs(qualified_model), stage, 211, num_nodes)
    results = {}
    for reference in (False, True):
        simt_reference_walk(reference)
        _up, phased, _monolithic = _run_device_forward_pair(
            device_node_records[stage], stage, pack, tensors
        )
        results[reference] = phased
    expected = _reference_forward(pack, tensors)
    for name, wanted in zip(
        ("up", "layer_output", "pre_gate", "interaction_output"), expected, strict=True
    ):
        _assert_close(results[False][name], wanted, f"{stage} cuBLAS {name}", TOLERANCE)
        _assert_close(
            results[False][name],
            results[True][name],
            f"{stage} cuBLAS/SIMT {name}",
            TOLERANCE,
        )


@pytest.mark.parametrize("num_nodes", [1, 7, 13])
@pytest.mark.parametrize("stage", ["h0_reverse", "h1_reverse"])
def test_cublas_reverse_matches_the_simt_reference(
    qualified_model,  # noqa: F811
    device_node_records,  # noqa: F811
    simt_reference_walk,
    stage,
    num_nodes,
):
    pack, tensors = _stage_case(_packs(qualified_model), stage, 213, num_nodes)
    up, _output, pre_gate, interaction = _reference_forward(pack, tensors)
    results = {}
    for reference in (False, True):
        simt_reference_walk(reference)
        phased, _monolithic = _run_device_reverse_pair(
            device_node_records[stage], stage, pack, tensors, up, pre_gate, interaction
        )
        results[reference] = phased
    names = ["message_adjoint", "density_adjoint", "up_adjoint"]
    if stage == "h1_reverse":
        names += ["previous"]
    for name in names:
        assert np.any(results[True][name] != 0), (stage, name)
        _assert_close(
            results[False][name],
            results[True][name],
            f"{stage} cuBLAS/SIMT {name}",
            TOLERANCE,
        )


@pytest.mark.parametrize("num_nodes", [1, 7, 13])
def test_cublas_fold_matches_the_numpy_transpose(
    qualified_model,
    device_node_records,
    num_nodes,  # noqa: F811
):
    from symmetrix.mh1_pipeline_device import Mh1DeviceWalk
    from symmetrix.mh1_pipeline_walk import reverse_panel_parameters

    record = device_node_records["h1_reverse"]
    pack, tensors = _stage_case(_packs(qualified_model), "h1_reverse", 217, num_nodes)
    linear = pack["linears"]["linear_up"]
    source_width = int(linear["output_dimension"])
    input_width = int(linear["input_dimension"])
    rng = np.random.default_rng(219 + num_nodes)
    source = rng.standard_normal(num_nodes * source_width).astype(np.float32)
    parameters = tensors["parameters"]
    panels = reverse_panel_parameters(pack, parameters)
    walker = Mh1DeviceWalk({"h1_reverse": record})
    try:
        source_ptr = walker._alloc(source)
        panels_ptr = walker._alloc(panels)
        parameters_ptr = walker._alloc(parameters)
        correction_ptr = walker._alloc(np.zeros(num_nodes * input_width, np.float32))
        walker._launch_fold(
            record, source_ptr, panels_ptr, correction_ptr, num_nodes, parameters_ptr
        )
        walker._sync()
        actual = walker._copy_out(
            correction_ptr, np.empty(num_nodes * input_width, dtype=np.float32)
        )
    finally:
        walker.close()
    rows = _gather_lmajor(source, linear["output_blocks"], num_nodes, source_width)
    expected = _scatter_lmajor(
        np.stack(
            [
                _linear_reverse(linear, parameters, rows[node])
                for node in range(num_nodes)
            ]
        ),
        linear["input_blocks"],
        input_width,
    )
    _assert_close(actual, expected, "cuBLAS fold", TOLERANCE)


# --------------------------------------------------------------------------
# Shared executor: validation, streams, lifecycle
# --------------------------------------------------------------------------


def _descriptor(**values):
    row = np.zeros(1, dtype=DESCRIPTOR_DTYPE)
    defaults = {
        "a_prefix": 0,
        "a_width": 8,
        "a_within": 0,
        "c_prefix": 0,
        "c_width": 12,
        "c_within": 0,
        "rows_per_node": 3,
        "k": 8,
        "n": 12,
        "b_off": 0,
        "accumulate": 0,
        "bias_off": -1,
        "finalize": 0,
        "add_skip": 0,
    }
    path_weight = values.pop("path_weight", 0.5)
    defaults.update(values)
    row["fields"][0] = [defaults[name] for name in FIELDS]
    row["path_weight"][0] = path_weight
    return row


def _device_buffers(cu, *arrays):
    pointers = []
    for array in arrays:
        err, pointer = cu.cuMemAlloc(array.nbytes)
        assert int(err) == 0
        assert int(cu.cuMemcpyHtoD(pointer, array, array.nbytes)[0]) == 0
        pointers.append(int(pointer))
    return pointers


@pytest.fixture
def driver_context():
    _require_cuda()
    from cuda.bindings import driver as cu

    err, device = cu.cuDeviceGet(0)
    assert int(err) == 0
    err, context = cu.cuDevicePrimaryCtxRetain(device)
    assert int(err) == 0
    assert int(cu.cuCtxSetCurrent(context)[0]) == 0
    allocations = []
    yield cu, allocations
    for pointer in allocations:
        cu.cuMemFree(pointer)
    cu.cuDevicePrimaryCtxRelease(device)


@pytest.mark.parametrize(
    ("kind", "forged", "message"),
    [
        (2, {"finalize": 1, "bias_off": 0}, "finalize"),
        (2, {"add_skip": 1}, "add_skip"),
        (3, {"add_skip": 1}, "add_skip"),
        (3, {"finalize": 1, "bias_off": -1}, "bias"),
        (2, {"k": 0}, "k"),
        (2, {"a_width": 4}, "a_width"),
        (2, {"c_within": 4}, "c_width"),
        (2, {"accumulate": 2}, "accumulate"),
        (4, {}, "kind"),
    ],
)
def test_executor_refuses_a_forged_descriptor_naming_the_phase(
    driver_context, kind, forged, message
):
    symmetrix = _native()
    descriptors = _descriptor(**forged).tobytes()
    with pytest.raises(ValueError, match=rf"forged_phase.*{message}"):
        symmetrix._mh1_cublas_validate_phase(descriptors, kind, "forged_phase")
    executor = symmetrix._Mh1CublasPhaseExecutor()
    try:
        with pytest.raises(ValueError, match="forged_phase"):
            executor.run(descriptors, kind, "forged_phase", 0, 0, 0, 1, 0)
    finally:
        executor.reset()


def _numpy_gemm(desc, a, b, c, nodes, bias=None):
    fields = dict(zip(FIELDS, desc["fields"][0].tolist(), strict=True))
    rows = nodes * fields["rows_per_node"]
    out = c.copy()
    a_base = nodes * fields["a_prefix"] + fields["a_within"]
    c_base = nodes * fields["c_prefix"] + fields["c_within"]
    k, n = fields["k"], fields["n"]
    panel = (
        b[fields["b_off"] : fields["b_off"] + k * n].reshape(k, n).astype(np.float64)
    )
    for row in range(rows):
        a_row = a[a_base + row * fields["a_width"] :][:k].astype(np.float64)
        value = float(desc["path_weight"][0]) * (a_row @ panel)
        target = slice(
            c_base + row * fields["c_width"], c_base + row * fields["c_width"] + n
        )
        if fields["accumulate"]:
            value = value + out[target]
        if fields["finalize"]:
            value = value + bias[fields["bias_off"] + fields["c_within"] :][:n]
        out[target] = value
    return out


def test_executor_matches_numpy_across_streams_instances_and_reset(driver_context):
    """Two executors alternate over two streams; a reset handle is recreated."""
    cu, allocations = driver_context
    symmetrix = _native()
    rng = np.random.default_rng(223)
    nodes = 37
    desc = _descriptor(
        a_prefix=2,
        a_width=20,
        a_within=4,
        c_prefix=1,
        c_width=28,
        c_within=8,
        rows_per_node=3,
        k=16,
        n=20,
        b_off=5,
        accumulate=1,
        path_weight=0.75,
    )
    a = rng.standard_normal(nodes * 2 + nodes * 3 * 20).astype(np.float32)
    b = rng.standard_normal(5 + 16 * 20).astype(np.float32)
    c = rng.standard_normal(nodes * 1 + nodes * 3 * 28 + 8).astype(np.float32)
    expected = _numpy_gemm(desc, a, b, c, nodes)
    err, first_stream = cu.cuStreamCreate(0)
    assert int(err) == 0
    err, second_stream = cu.cuStreamCreate(0)
    assert int(err) == 0
    executors = [symmetrix._Mh1CublasPhaseExecutor() for _ in range(2)]
    try:
        for round_index, stream in enumerate(
            (first_stream, second_stream, first_stream, 0)
        ):
            executor = executors[round_index % 2]
            if round_index == 2:
                executor.reset()
            a_ptr, b_ptr, c_ptr = _device_buffers(cu, a, b, c)
            allocations.extend((a_ptr, b_ptr, c_ptr))
            executor.run(
                desc.tobytes(),
                2,
                "stream_phase",
                a_ptr,
                c_ptr,
                b_ptr,
                nodes,
                int(stream),
            )
            assert int(cu.cuCtxSynchronize()[0]) == 0
            actual = np.empty_like(c)
            assert int(cu.cuMemcpyDtoH(actual, c_ptr, c.nbytes)[0]) == 0
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    finally:
        for executor in executors:
            executor.reset()
        cu.cuStreamDestroy(first_stream)
        cu.cuStreamDestroy(second_stream)


def test_executor_skips_an_empty_node_range(driver_context):
    cu, allocations = driver_context
    symmetrix = _native()
    c = np.full(64, 7.0, dtype=np.float32)
    (c_ptr,) = _device_buffers(cu, c)
    allocations.append(c_ptr)
    executor = symmetrix._Mh1CublasPhaseExecutor()
    try:
        executor.run(_descriptor().tobytes(), 2, "empty_phase", 0, c_ptr, 0, 0, 0)
    finally:
        executor.reset()
    actual = np.empty_like(c)
    assert int(cu.cuMemcpyDtoH(actual, c_ptr, c.nbytes)[0]) == 0
    assert np.all(actual == 7.0)


# --------------------------------------------------------------------------
# Native admission
# --------------------------------------------------------------------------


def _forward_bind(a_field, c_field, b_field):
    return [
        getattr(_NodeProgramForwardArgsV1, name).offset
        for name in (a_field, c_field, b_field)
    ]


def _reverse_bind(a_field, c_field, b_field):
    return [
        getattr(_NodeProgramReverseArgsV1, name).offset
        for name in (a_field, c_field, b_field)
    ]


@pytest.mark.parametrize(
    ("reverse", "suffix", "kind", "bind", "scalar_size", "message"),
    [
        (
            False,
            "gate",
            2,
            _forward_bind("gated", "pre_gate", "linear_parameters"),
            4,
            "gate",
        ),
        (
            False,
            "linear_1_gemm",
            2,
            _forward_bind("messages", "pre_gate", "linear_parameters"),
            8,
            "FP32",
        ),
        (
            False,
            "linear_1_gemm",
            2,
            _forward_bind("messages", "messages", "linear_parameters"),
            4,
            "bind",
        ),
        (
            False,
            "linear_1_gemm",
            2,
            _forward_bind("messages", "pre_gate", "contracted"),
            4,
            "bind",
        ),
        (False, "linear_1_gemm", 2, [26, 72, 48], 4, "bind"),
        (
            True,
            "linear_1_gemm",
            2,
            _reverse_bind("pre_gate_adjoint", "message_adjoint", "linear_parameters"),
            4,
            "bind",
        ),
        (
            True,
            "linear_1_gemm",
            2,
            _reverse_bind("pre_gate_adjoint", "up", "prepared_reverse_weights"),
            4,
            "bind",
        ),
    ],
)
def test_native_admission_refuses_forged_cublas_phases(
    reverse, suffix, kind, bind, scalar_size, message
):
    symmetrix = _require_cuda()
    with pytest.raises(ValueError, match=message):
        symmetrix._mh1_cublas_admit_phase(
            reverse, suffix, kind, bind, scalar_size, _descriptor().tobytes()
        )


def test_native_admission_accepts_the_armed_bind_table():
    symmetrix = _require_cuda()
    for suffix, (kind, a_field, c_field, b_field) in FORWARD_ARMED.items():
        descriptor = _descriptor(finalize=1, bias_off=3) if kind == 3 else _descriptor()
        symmetrix._mh1_cublas_admit_phase(
            False,
            suffix,
            kind,
            _forward_bind(a_field, c_field, b_field),
            4,
            descriptor.tobytes(),
        )
    for suffix, (kind, a_field, c_field, b_field) in REVERSE_ARMED.items():
        symmetrix._mh1_cublas_admit_phase(
            True,
            suffix + "_wave1",
            kind,
            _reverse_bind(a_field, c_field, b_field),
            4,
            _descriptor().tobytes(),
        )


def test_native_staged_walks_alternate_and_reload(qualified_model, tmp_path):  # noqa: F811
    """Two evaluators share one bundle; a reload rebuilds the cuBLAS state."""
    symmetrix = _require_cuda()
    from mh1_stage_set_utils import prepare_mh1_stage_set
    from symmetrix.mh1_pipeline_topology import load_mh1_pipeline_bundle
    from test_mh1 import _mh1_sparse_multiblock_graph

    data, path = qualified_model
    cache_root = tmp_path / "cache"
    cache_root.mkdir(mode=0o700)
    loader = symmetrix.MACENonlinearKokkosFloat(str(path))
    prepared = prepare_mh1_stage_set(
        data, target="sm_120", cache_root=str(cache_root), evaluator=loader
    )
    del loader
    num_nodes, _types, num_neigh, sources, _neigh_types, xyz, radius = (
        _mh1_sparse_multiblock_graph(1024, 512)
    )
    node_types = (np.arange(num_nodes, dtype=np.int32) % 2).astype(np.int32)
    neigh_types = node_types[sources]

    def evaluator():
        value = symmetrix.MACENonlinearKokkosFloat(str(path))
        value.set_streamed_edges("direct")
        load_mh1_pipeline_bundle(
            value,
            prepared["bundle"],
            prepared["packet_extents"],
            prepared["model_extents"],
        )
        value.set_mh1_pipeline_walk("native")
        token = value._prepare_factorized_graph(
            num_nodes, node_types, num_neigh, sources, neigh_types
        )
        return value, token

    def energies(value, token):
        value._compute_prepared_factorized(token, np.asarray(xyz).reshape(-1), radius)
        assert value.mh1_last_evaluation_ran_walk
        return np.array(value.node_energies, copy=True)

    first, first_token = evaluator()
    second, second_token = evaluator()
    reference = energies(first, first_token)
    assert np.all(np.isfinite(reference))
    for value, token in ((second, second_token), (first, first_token)) * 2:
        np.testing.assert_allclose(
            energies(value, token), reference, rtol=1e-5, atol=1e-6
        )
    load_mh1_pipeline_bundle(
        first, prepared["bundle"], prepared["packet_extents"], prepared["model_extents"]
    )
    first_token = first._prepare_factorized_graph(
        num_nodes, node_types, num_neigh, sources, neigh_types
    )
    np.testing.assert_allclose(
        energies(first, first_token), reference, rtol=1e-5, atol=1e-6
    )
    del first, second
