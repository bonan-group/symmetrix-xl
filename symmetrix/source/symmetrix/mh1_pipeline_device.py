"""MH1 pipeline walk on the sm_120 device artifacts (M3 Task 6).

The device-launch harness of the execution flip (Rulings 58/59a): every
stage launch of the host walk becomes a ``cuLaunchKernel`` of the artifact's
``__global__`` entry with the SAME packaged ABI args structs (the pointer
fields hold device addresses, structs pass by value), while the composition
- the streamed block accumulation, the adjoint assembly, the parameter
packing, and the reductions - stays the production module's host-side code,
so the sequence semantics are shared and only the stage numerics move to
the device.

The sm_120 h artifacts export the Ruling-40 up interlude as a ``__global__``
mirror of the host wrapper (Ruling 51 kept the device helpers always-inline
in the kernel and deferred this export to this task), so the device walk
launches the same source/binary the stage entry runs and the Ruling-40
cross-check holds on device (asserted per layer).

Domain discipline (Ruling 44): this harness binds the CUDA-domain oracle
token (``e1f6f08f...``, the whole-module spline path's per-path energies
digest) - never the CPU token. The harness is qualification-grade: the
calculator's CUDA backend keeps the whole-module plugin until a native
device walk exists (the support-matrix boundary recorded in the Task-6
ledger).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .mh1_pipeline_projection import (
    compact_spline_types,
    receiver_blocks,
    type_segmentation,
)
from .mh1_pipeline_stages import (
    _message_render_payload,
    _radial_render_payload,
    get_stage_spec,
)
from .mh1_pipeline_walk import (
    STREAMED_EDGE_BLOCK_SIZE_DEVICE,
    _MessageReverseArgsV1,
    _NodeProgramForwardArgsV1,
    _NodeProgramReverseArgsV1,
    _RadialEdgeArgsV1,
    _RadialForwardArgsV1,
    _RadialSourceArgsV1,
    _RadialSplineV1,
    _ReadoutArgsV1,
    _SENTINEL,
    _message_extents,
    _pipeline_scalar_dtype,
    _radial_extents,
    _reduced_model_arrays,
    _validate_l0_projection,
    embedding_layer_input,
    node_program_pack,
    node_species_index,
    packed_node_program_parameters,
    packed_readout_tensors,
    product_tree_payload,
    reduce_stress,
    reverse_panel_parameters,
)

__all__ = ["Mh1DeviceWalk"]

_THREADS_PER_BLOCK = 256
_NODE_PROGRAM_THREADS = 128
_PHASE_GEMM_GRID = 1024
# Node-program phase kinds 2/3: cuBLAS SGEMM (FP32 sm_120), kind 3 followed by
# the phase's `_epilogue` bias kernel.
_PHASE_KIND_CUBLAS = 2
_PHASE_KIND_CUBLAS_EPILOGUE = 3
_CUBLAS_DESCRIPTOR_DTYPE = np.dtype([("fields", "<i4", (14,)), ("path_weight", "<f4")])
_CUBLAS_ROWS_PER_NODE = 6
_CUBLAS_N = 8
_CUBLAS_FINALIZE = 12
_FORWARD_PHASE_SUFFIXES = (
    (
        "linear_1_gemm",
        "gate",
        "linear_2_gemm",
        "product_contract",
    ),
    (
        "linear_1_gemm",
        "linear_res_gemm",
        "gate",
        "linear_2_gemm",
        "product_contract",
    ),
)
_REVERSE_PHASE_SUFFIXES = (
    (
        "product_contract",
        "linear_2_gemm",
        "gate",
        "linear_1_gemm",
    ),
    (
        "product_contract",
        "linear_2_gemm",
        "gate",
        "linear_res_gemm",
        "normalize",
        "linear_1_gemm",
        "linear_up_gemm",
        "add_previous",
    ),
)
_CUDA_GRID_X_LIMIT = (1 << 31) - 1


def _declared_split_address(addresses, key):
    """The split address, or NULL only when the caller declares it absent.

    A descriptor-4 launch record must name every type pointer. ``None`` is
    the explicit absent-split sentinel; a missing key is a programming error,
    not an implicit "no split".
    """
    if key not in addresses:
        raise KeyError(
            f"{key} is required for a descriptor-4 launch; "
            "pass None to declare an absent split"
        )
    address = addresses[key]
    return 0 if address is None else address


def _int32_pointer(pointer):
    return ctypes.cast(ctypes.c_void_p(pointer), ctypes.POINTER(ctypes.c_int32))


def _double_pointer(pointer):
    return ctypes.cast(ctypes.c_void_p(pointer), ctypes.POINTER(ctypes.c_double))


class Mh1DeviceWalk:
    """The sm_120 device arm of the production MH1 pipeline walk.

    Loads one CUDA module per needed stage record (the sm_120 cubins the
    bundle prepared), mirrors the host walk's launches on the device, and
    keeps every composition step in the shared host code. The context is
    the device's primary context; ``close()`` releases every allocation,
    module, and the context reference.

    ``precision`` selects the scalar every arena, sentinel, and boundary
    tensor uses. It must be the precision the stage records were prepared at:
    an FP64 walk over FP32 cubins (or the reverse) would read a half-width
    arena, so the two are never mixed implicitly.
    """

    # Defaults let the launch-shape seams (which only need the parameter
    # structs) be exercised without a device context; every constructor-built
    # walk overwrites them from ``precision``.
    precision = "float32"
    scalar_dtype = np.dtype(np.float32)
    scalar_sentinel = _SENTINEL

    def __init__(self, records, *, precision="float32", gemm_reference=False):
        if precision not in ("float32", "float64"):
            raise ValueError(
                f"MH1 device walk precision must be float32 or float64; "
                f"got {precision!r}"
            )
        # ``gemm_reference`` launches each cuBLAS phase's in-artifact SIMT
        # kernel instead (cuBLAS-vs-SIMT parity and like-for-like profiles).
        self._gemm_reference = bool(gemm_reference)
        self._cublas = None
        self._cublas_phases = {}
        self._up_interlude_phases = {}
        self._phase_threads = {}
        from cuda.bindings import driver as cu

        self.precision = precision
        self.scalar_dtype = _pipeline_scalar_dtype(precision)
        self.scalar_sentinel = self.scalar_dtype.type(_SENTINEL)
        self._cu = cu
        self._records = records
        self._modules = {}
        self._functions = {}
        self._allocations = []
        self._reverse_panel_allocations = {}
        self.factored_r0_forward_launch_count = 0
        self.factored_h0_projection_count = 0
        self.factored_h0_reverse_projection_count = 0
        self.factored_r0_reverse_launch_count = 0
        self.factored_h0_fallback_count = 0
        err, self._device = cu.cuDeviceGet(0)
        self._check(err, "cuDeviceGet")
        err, context = cu.cuDevicePrimaryCtxRetain(self._device)
        self._check(err, "cuDevicePrimaryCtxRetain")
        self._context = context
        err, previous = cu.cuCtxGetCurrent()
        self._check(err, "cuCtxGetCurrent")
        self._previous_context = previous if int(previous or 0) else None
        # cuCtxSetCurrent returns only the CUresult (no out-params).
        self._check(cu.cuCtxSetCurrent(context), "cuCtxSetCurrent")

    def _phase_thread_map(self):
        """Per-(stage, phase) launch width, created on first use.

        A walk built without ``__init__`` (the phase-metadata stubs) has no
        instance mapping yet; the widths are per-walk launch state, so the
        map is created here rather than defaulted at class scope where one
        walk would observe another's phases.
        """

        threads = self.__dict__.get("_phase_threads")
        if threads is None:
            threads = self._phase_threads = {}
        return threads

    # -- driver plumbing ---------------------------------------------------

    @staticmethod
    def _check(result, what):
        # The driver module lives on the instance only after __init__ builds
        # it, and the FIRST check runs inside __init__: import it here.
        from cuda.bindings import driver as cu

        error = result[0] if isinstance(result, tuple) else result
        if error != cu.CUresult.CUDA_SUCCESS:
            name = error.name if hasattr(error, "name") else str(error)
            raise RuntimeError(f"CUDA driver error in {what}: {name}")

    def _module(self, record):
        module = self._modules.get(record["stage"])
        if module is None:
            data = Path(record["path"]).read_bytes()
            err, module = self._cu.cuModuleLoadData(data)
            self._check(err, f"cuModuleLoadData({record['stage']})")
            self._modules[record["stage"]] = module
        return module

    def _function(self, record, name):
        key = (record["stage"], name)
        function = self._functions.get(key)
        if function is None:
            err, function = self._cu.cuModuleGetFunction(self._module(record), name)
            self._check(err, f"cuModuleGetFunction({key[1]})")
            self._functions[key] = function
        return function

    def _constant(self, record, name, dtype, count=1):
        err, address, size = self._cu.cuModuleGetGlobal(
            self._module(record), name.encode()
        )
        self._check(err, f"cuModuleGetGlobal({name})")
        values = np.empty(count, dtype=dtype)
        if size != values.nbytes:
            raise RuntimeError(
                f"CUDA constant {name} has {size} bytes; expected {values.nbytes}"
            )
        self._check(
            self._cu.cuMemcpyDtoH(values, address, values.nbytes),
            f"cuMemcpyDtoH({name})",
        )
        return values

    def _phase_metadata(self, record, suffixes, direction, entry_stage=None):
        entry_stage = record["stage"] if entry_stage is None else entry_stage
        stem = f"symmetrix_mh1_{entry_stage}"
        count = int(self._constant(record, f"{stem}_phase_count_v1", np.int32)[0])
        if count < len(suffixes):
            raise RuntimeError(
                f"{record['stage']} exports only {count} {direction} phases"
            )
        kinds = self._constant(record, f"{stem}_phase_kind_v1", np.int32, count=count)
        names = [
            value.decode("ascii").split("\0", 1)[0]
            for value in self._constant(
                record, f"{stem}_phase_names_v1", np.dtype("S64"), count=count
            )
        ]
        if any(not name for name in names):
            raise RuntimeError(f"{record['stage']} exports an empty phase name")
        # Resolve every declared function before launching any of them: a
        # partial export set is an admission error, never a monolithic fallback.
        for index, suffix in enumerate(names):
            self._function(record, f"{stem}_phase{index}_{suffix}".encode())
        try:
            threads = self._constant(
                record, f"{stem}_phase_threads_v1", np.int32, count=count
            ).tolist()
        except RuntimeError:
            threads = [_NODE_PROGRAM_THREADS] * count
        phase_threads = self._phase_thread_map()
        for index, width in enumerate(threads):
            phase_threads[(entry_stage, index)] = int(width)
        kinds = kinds.tolist()
        if any(kind >= _PHASE_KIND_CUBLAS for kind in kinds):
            counts = self._constant(
                record, f"{stem}_phase_desc_count_v1", np.int32, count=count
            ).tolist()
            for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True)):
                if kind >= _PHASE_KIND_CUBLAS:
                    self._cublas_phase(
                        record,
                        index,
                        suffix,
                        kind,
                        counts[index],
                        direction,
                        entry_stage,
                    )
        return kinds, names

    def _cublas_phase(
        self, record, index, suffix, kind, count, direction, entry_stage=None
    ):
        """Admit one kind 2/3 phase once: descriptors, bind table, epilogue."""
        entry_stage = record["stage"] if entry_stage is None else entry_stage
        key = (entry_stage, index)
        phase = self._cublas_phases.get(key)
        if phase is not None:
            return phase
        from . import symmetrix as native

        name = f"symmetrix_mh1_{entry_stage}_phase{index}_{suffix}"
        descriptors = self._constant(
            record, f"{name}_desc_v1", _CUBLAS_DESCRIPTOR_DTYPE, count=count
        )
        bind = self._constant(record, f"{name}_bind_v1", np.int32, count=3).tolist()
        native._mh1_cublas_admit_phase(
            direction == "reverse",
            suffix,
            kind,
            bind,
            self.scalar_dtype.itemsize,
            descriptors.tobytes(),
        )
        fields = descriptors["fields"]
        finalize = fields[:, _CUBLAS_FINALIZE] != 0
        phase = {
            "name": name,
            "descriptors": descriptors.tobytes(),
            "bind": bind,
            "epilogue": (
                self._function(record, f"{name}_epilogue".encode())
                if kind == _PHASE_KIND_CUBLAS_EPILOGUE
                else None
            ),
            "epilogue_extent": int(
                np.max(
                    fields[finalize, _CUBLAS_ROWS_PER_NODE].astype(np.int64)
                    * fields[finalize, _CUBLAS_N],
                    initial=0,
                )
            ),
        }
        self._cublas_phases[key] = phase
        return phase

    def _launch_node_phase(
        self,
        record,
        index,
        kind,
        suffix,
        args,
        parameters,
        nodes,
        entry_stage=None,
    ):
        """One node-program phase: the artifact kernel, or for kind 2/3 the
        cuBLAS executor on the operands the bind table names (plus the kind 3
        bias epilogue), unless this walk launches the SIMT reference."""
        entry_stage = record["stage"] if entry_stage is None else entry_stage
        name = f"symmetrix_mh1_{entry_stage}_phase{index}_{suffix}"
        if kind < _PHASE_KIND_CUBLAS or self._gemm_reference:
            self._launch(
                self._function(record, name.encode()),
                parameters,
                _PHASE_GEMM_GRID if kind else max(1, nodes),
                threads=self._phase_thread_map().get(
                    (entry_stage, index), _NODE_PROGRAM_THREADS
                ),
            )
            return
        phase = self._cublas_phases[(entry_stage, index)]
        raw = bytes(args)
        a, c, b = (
            int.from_bytes(raw[offset : offset + 8], "little")
            for offset in phase["bind"]
        )
        if self._cublas is None:
            from . import symmetrix as native

            self._cublas = native._Mh1CublasPhaseExecutor()
        self._cublas.run(phase["descriptors"], kind, name, a, c, b, nodes, 0)
        if phase["epilogue"] is not None and nodes > 0:
            self._launch(
                phase["epilogue"],
                parameters,
                min(_PHASE_GEMM_GRID, self._grid_for(nodes * phase["epilogue_extent"])),
                threads=_NODE_PROGRAM_THREADS,
            )

    def _forward_phase_metadata(self, record, factored=False):
        layer = int(get_stage_spec(record["stage"]).layer)
        entry_stage = record["stage"]
        suffixes = _FORWARD_PHASE_SUFFIXES[layer]
        if record["stage"] == "h0_forward":
            entry_stage = "h0_forward" if factored else "h0_forward_unfactored"
            if factored:
                suffixes = (
                    "gate",
                    "linear_2_gemm",
                    "product_contract",
                )
        return self._phase_metadata(record, suffixes, "forward", entry_stage)

    def _up_interlude_metadata(self, record):
        cached = self._up_interlude_phases.get(record["stage"])
        if cached is not None:
            return cached
        stem = f"symmetrix_mh1_{record['stage']}_up_interlude"
        count = int(self._constant(record, f"{stem}_count_v1", np.int32)[0])
        if count < 2:
            raise RuntimeError(f"{record['stage']} exports an incomplete up interlude")
        kinds = self._constant(record, f"{stem}_kind_v1", np.int32, count=count)
        names = [
            value.decode("ascii").split("\0", 1)[0]
            for value in self._constant(
                record, f"{stem}_names_v1", np.dtype("S64"), count=count
            )
        ]
        expected_names = ["init"]
        expected_names.extend(
            "gemm" if index == 1 else f"gemm_wave{index - 1}"
            for index in range(1, count - 1)
        )
        expected_names.append("finalize")
        expected_kinds = [0, *([1] * (count - 2)), 0]
        if names != expected_names:
            raise RuntimeError(f"{record['stage']} exports an invalid up interlude")
        for index, kind in enumerate(kinds.tolist()):
            if index in (0, count - 1):
                if kind != expected_kinds[index]:
                    raise RuntimeError(
                        f"{record['stage']} exports an invalid up interlude"
                    )
            elif kind not in (1, _PHASE_KIND_CUBLAS) or (
                kind == _PHASE_KIND_CUBLAS and self.scalar_dtype.itemsize != 4
            ):
                raise RuntimeError(f"{record['stage']} exports an invalid up interlude")
        # Resolve the complete family before its first launch; old or partial
        # artifacts fail closed instead of selecting a serial device fallback.
        for suffix in names:
            self._function(record, f"{stem}_{suffix}".encode())
        kinds = kinds.tolist()
        if _PHASE_KIND_CUBLAS in kinds:
            from . import symmetrix as native

            counts = self._constant(
                record, f"{stem}_desc_count_v1", np.int32, count=count
            )
            for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True)):
                if kind != _PHASE_KIND_CUBLAS:
                    continue
                if counts[index] <= 0:
                    raise RuntimeError(
                        f"{record['stage']} up interlude {suffix} has no descriptor"
                    )
                name = f"{stem}_{suffix}"
                descriptors = self._constant(
                    record,
                    f"{name}_desc_v1",
                    _CUBLAS_DESCRIPTOR_DTYPE,
                    count=int(counts[index]),
                )
                native._mh1_cublas_validate_phase(descriptors.tobytes(), kind, name)
                self._cublas_phases[(record["stage"], "up_interlude", index)] = {
                    "name": name,
                    "descriptors": descriptors.tobytes(),
                }
        metadata = (kinds, names)
        self._up_interlude_phases[record["stage"]] = metadata
        return metadata

    def _reverse_phase_metadata(self, record, factored=False):
        layer = int(get_stage_spec(record["stage"]).layer)
        suffixes = _REVERSE_PHASE_SUFFIXES[layer]
        entry_stage = record["stage"]
        if record["stage"] == "h0_reverse":
            entry_stage = "h0_reverse" if factored else "h0_reverse_unfactored"
            if factored:
                suffixes = ("product_contract", "linear_2_gemm", "gate")
        kinds, names = self._phase_metadata(record, suffixes, "reverse", entry_stage)
        stem = f"symmetrix_mh1_{entry_stage}"
        panel_count = int(self._constant(record, f"{stem}_panel_count_v1", np.int32)[0])
        return kinds, panel_count, names

    def _alloc(self, array):
        contiguous = np.ascontiguousarray(array)
        err, pointer = self._cu.cuMemAlloc(contiguous.nbytes)
        self._check(err, "cuMemAlloc")
        # Plain int: the CUdeviceptr handle is not ctypes-convertible, but
        # every struct field and scalar buffer below needs a bare address.
        pointer = int(pointer)
        self._allocations.append(pointer)
        self._check(
            self._cu.cuMemcpyHtoD(pointer, contiguous, contiguous.nbytes),
            "cuMemcpyHtoD",
        )
        return pointer

    def _reverse_panel_allocation(self, model_data, layer, panels):
        """Reuse one owned device panel per model, layer, and walk precision."""
        key = (id(model_data), self.precision, layer)
        cached = self._reverse_panel_allocations.get(key)
        if cached is not None:
            _model_data, pointer, count = cached
            return pointer, count
        pointer = self._alloc(panels)
        # Keep the model alive with its device panels so an id cannot be
        # recycled for a different model during this walk's lifetime.
        self._reverse_panel_allocations[key] = (
            model_data,
            pointer,
            int(panels.size),
        )
        return pointer, int(panels.size)

    def _empty(self, dtype, count):
        return self._alloc(np.zeros(count, dtype=dtype))

    def _copy_out(self, pointer, host):
        self._check(self._cu.cuMemcpyDtoH(host, pointer, host.nbytes), "cuMemcpyDtoH")
        return host

    def _launch(
        self,
        function,
        parameters,
        grid_blocks,
        threads=_THREADS_PER_BLOCK,
        shared_bytes=0,
        grid_y=1,
    ):
        # cuda-python: kernelParams takes the ADDRESS of the pointer array
        # (an int), and `extra` must be an integer (0), not None.
        params_address = ctypes.addressof(parameters) if parameters is not None else 0
        self._check(
            self._cu.cuLaunchKernel(
                function,
                grid_blocks,
                grid_y,
                1,
                threads,
                1,
                1,
                shared_bytes,
                0,
                params_address,
                0,
            ),
            "cuLaunchKernel",
        )

    def _sync(self):
        self._check(self._cu.cuCtxSynchronize(), "cuCtxSynchronize")

    @staticmethod
    def _grid(count):
        return max(1, (count + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK)

    @staticmethod
    def _grid_for(count, threads=_NODE_PROGRAM_THREADS):
        return max(1, (count + threads - 1) // threads)

    @staticmethod
    def _params(*buffers):
        """The kernel parameter array: one pointer per argument value."""

        pointers = (ctypes.c_void_p * len(buffers))()
        for index, buffer in enumerate(buffers):
            pointers[index] = ctypes.cast(buffer, ctypes.c_void_p)
        return pointers

    @staticmethod
    def _assign(args, name, address):
        """Store a device address in a struct field per its declared type:
        c_void_p fields take the bare int; typed pointer fields get a cast."""
        field_type = dict(type(args)._fields_)[name]
        if field_type is ctypes.c_void_p:
            setattr(args, name, address)
        else:
            setattr(args, name, ctypes.cast(address, field_type))

    @staticmethod
    def _struct_buffer(value):
        # create_string_buffer refuses ctypes.Structure instances; copy the
        # raw bytes instead.
        return (ctypes.c_char * ctypes.sizeof(value)).from_buffer_copy(value)

    @staticmethod
    def _scalar_buffer(value):
        return ctypes.create_string_buffer(value.tobytes(), value.nbytes)

    def close(self):
        # The cuBLAS handle lives in this walk's context: destroy it while
        # the context is current and before any module or allocation goes.
        if self._cublas is not None:
            self._cublas.reset()
            self._cublas = None
        self._cublas_phases.clear()
        self._up_interlude_phases.clear()
        self._phase_thread_map().clear()
        for pointer in self._allocations:
            self._check(self._cu.cuMemFree(pointer), "cuMemFree")
        self._allocations.clear()
        self._reverse_panel_allocations.clear()
        for module in self._modules.values():
            self._check(self._cu.cuModuleUnload(module), "cuModuleUnload")
        self._modules.clear()
        self._functions.clear()
        if self._previous_context is not None:
            self._check(
                self._cu.cuCtxSetCurrent(self._previous_context),
                "cuCtxSetCurrent(previous)",
            )
        self._check(
            self._cu.cuDevicePrimaryCtxRelease(self._device),
            "cuDevicePrimaryCtxRelease",
        )

    # -- per-family device launches ----------------------------------------

    def _launch_up_interlude(
        self,
        record,
        layer_input_ptr,
        parameters_ptr,
        h1_bias_ptr,
        node_species_ptr,
        up_ptr,
        num_nodes,
    ):
        kinds, names = self._up_interlude_metadata(record)
        parameters = self._params(
            self._scalar_buffer(np.uint64(layer_input_ptr)),
            self._scalar_buffer(np.uint64(parameters_ptr)),
            self._scalar_buffer(np.uint64(h1_bias_ptr)),
            self._scalar_buffer(np.uint64(node_species_ptr)),
            self._scalar_buffer(np.uint64(up_ptr)),
            self._scalar_buffer(np.int32(num_nodes)),
        )
        stem = f"symmetrix_mh1_{record['stage']}_up_interlude"
        for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True)):
            name = f"{stem}_{suffix}"
            if kind == _PHASE_KIND_CUBLAS and not self._gemm_reference:
                phase = self._cublas_phases[(record["stage"], "up_interlude", index)]
                if self._cublas is None:
                    from . import symmetrix as native

                    self._cublas = native._Mh1CublasPhaseExecutor()
                self._cublas.run(
                    phase["descriptors"],
                    kind,
                    phase["name"],
                    layer_input_ptr,
                    up_ptr,
                    parameters_ptr,
                    num_nodes,
                    0,
                )
                continue
            self._launch(
                self._function(record, f"{name}".encode()),
                parameters,
                _PHASE_GEMM_GRID if kind else max(1, num_nodes),
                threads=_NODE_PROGRAM_THREADS,
            )

    def _node_program_forward_args(self, record, num_nodes, pointers):
        args = _NodeProgramForwardArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.flags = 0
        args.num_nodes = num_nodes
        args.layer = int(get_stage_spec(record["stage"]).layer)
        self._assign(args, "layer_input", pointers["layer_input"])
        self._assign(args, "messages", pointers["messages"])
        self._assign(args, "node_density", pointers["node_density"])
        self._assign(args, "linear_parameters", pointers["parameters"])
        if pointers.get("product_weights") is not None:
            self._assign(args, "product_weights", pointers["product_weights"])
            args.product_num_m = int(pointers["product_num_m"])
            args.product_channels = int(pointers["product_channels"])
            args.product_species = int(pointers["product_species"])
        if pointers.get("node_species") is not None:
            self._assign(args, "node_species", pointers["node_species"])
        if pointers.get("h0_residual") is not None:
            self._assign(args, "h0_residual", pointers["h0_residual"])
            args.h0_residual_width = int(pointers["h0_residual_width"])
        self._assign(args, "up", pointers["up"])
        self._assign(args, "pre_gate", pointers["pre_gate"])
        self._assign(args, "interaction_output", pointers["interaction_output"])
        self._assign(args, "layer_output", pointers["layer_output"])
        self._assign(args, "gated", pointers["gated"])
        self._assign(args, "skip_block", pointers["skip_block"])
        self._assign(args, "contracted", pointers["contracted"])
        if pointers.get("residual_output") is not None:
            self._assign(args, "residual_output", pointers["residual_output"])
        return args

    def _node_program_forward(self, record, num_nodes, pointers, factored=False):
        args = self._node_program_forward_args(record, num_nodes, pointers)
        entry_stage = record["stage"]
        if record["stage"] == "h0_forward":
            entry_stage = "h0_forward" if factored else "h0_forward_unfactored"
        if factored:
            args.messages = None
        kinds, names = self._forward_phase_metadata(record, factored=factored)
        parameters = self._params(self._struct_buffer(args))
        for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True)):
            self._launch_node_phase(
                record,
                index,
                kind,
                suffix,
                args,
                parameters,
                num_nodes,
                entry_stage,
            )

    def _node_program_reverse_args(self, record, num_nodes, pointers):
        args = _NodeProgramReverseArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.flags = 0
        args.num_nodes = num_nodes
        args.layer = int(get_stage_spec(record["stage"]).layer)
        self._assign(args, "up", pointers["up"])
        self._assign(args, "messages", pointers["messages"])
        self._assign(args, "node_density", pointers["node_density"])
        self._assign(args, "layer_output_adjoint", pointers["layer_output_adjoint"])
        self._assign(args, "linear_parameters", pointers["parameters"])
        if pointers.get("product_weights") is not None:
            self._assign(args, "product_weights", pointers["product_weights"])
        if pointers.get("node_species") is not None:
            self._assign(args, "node_species", pointers["node_species"])
        if pointers.get("h0_residual") is not None:
            self._assign(args, "h0_residual", pointers["h0_residual"])
            args.h0_residual_width = int(pointers["h0_residual_width"])
        self._assign(args, "previous_layer_adjoint", pointers["previous"])
        self._assign(args, "message_adjoint", pointers["message_adjoint"])
        self._assign(args, "up_adjoint", pointers["up_adjoint"])
        self._assign(args, "density_adjoint", pointers["density_adjoint"])
        self._assign(args, "pre_gate_row", pointers["pre_gate_row"])
        self._assign(args, "gated", pointers["gated"])
        self._assign(args, "interaction_row", pointers["interaction_row"])
        self._assign(args, "pre_gate_adjoint", pointers["pre_gate_adjoint"])
        self._assign(args, "gated_adjoint", pointers["gated_adjoint"])
        self._assign(args, "interaction_adjoint", pointers["interaction_adjoint"])
        self._assign(args, "contracted_adjoint", pointers["contracted_adjoint"])
        self._assign(args, "up_input_adjoint", pointers["up_input_adjoint"])
        self._assign(args, "density_path_values", pointers["density_path_values"])
        self._assign(args, "retained_pre_gate", pointers["retained_pre_gate"])
        self._assign(
            args,
            "retained_interaction_output",
            pointers["retained_interaction_output"],
        )
        self._assign(
            args, "prepared_reverse_weights", pointers["prepared_reverse_weights"]
        )
        return args

    def _node_program_reverse(self, record, num_nodes, pointers, factored=False):
        args = self._node_program_reverse_args(record, num_nodes, pointers)
        entry_stage = record["stage"]
        if record["stage"] == "h0_reverse":
            entry_stage = "h0_reverse" if factored else "h0_reverse_unfactored"
        if factored:
            args.messages = None
            args.message_adjoint = None
        kinds, panel_count, names = self._reverse_phase_metadata(
            record, factored=factored
        )
        if int(pointers["prepared_reverse_weights_count"]) != panel_count:
            raise RuntimeError(
                f"{record['stage']} prepared {pointers['prepared_reverse_weights_count']} "
                f"reverse panel values; the artifact requires {panel_count}"
            )
        parameters = self._params(self._struct_buffer(args))
        for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True)):
            self._launch_node_phase(
                record, index, kind, suffix, args, parameters, num_nodes, entry_stage
            )

    def _launch_fold(
        self,
        record,
        source_adjoint_ptr,
        panels_ptr,
        correction_ptr,
        num_nodes,
        parameters_ptr,
    ):
        """Reuse h1's ascending linear_up reverse waves as the adjoint fold."""
        if get_stage_spec(record["stage"]).layer != 1 or not record["stage"].endswith(
            "_reverse"
        ):
            raise RuntimeError("MH1 fold requires the h1_reverse node program")
        kinds, _panel_count, names = self._reverse_phase_metadata(record)
        selected = [
            (index, kind, suffix)
            for index, (kind, suffix) in enumerate(zip(kinds, names, strict=True))
            if suffix == "linear_up_gemm" or suffix.startswith("linear_up_gemm_wave")
        ]
        if not selected or any(
            kind not in (1, _PHASE_KIND_CUBLAS) for _index, kind, _suffix in selected
        ):
            raise RuntimeError("h1_reverse linear_up GEMM phases are incomplete")
        args = _NodeProgramReverseArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.num_nodes = num_nodes
        args.layer = 1
        self._assign(args, "up_adjoint", source_adjoint_ptr)
        self._assign(args, "up_input_adjoint", correction_ptr)
        self._assign(args, "prepared_reverse_weights", panels_ptr)
        # The reverse A-load masks live in the h1 linear parameter pack.
        self._assign(args, "linear_parameters", parameters_ptr)
        parameters = self._params(self._struct_buffer(args))
        for index, kind, suffix in selected:
            self._launch_node_phase(
                record, index, kind, suffix, args, parameters, num_nodes
            )

    def _readout(self, record, num_nodes, energy_scale, pointers):
        args = _ReadoutArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.flags = 0
        args.num_nodes = num_nodes
        args.layer_count = 2
        args.reserved = 0
        args.energy_scale = float(energy_scale)
        args.layer_output[0] = pointers["layer_output_0"]
        args.layer_output[1] = pointers["layer_output_1"]
        args.readout_parameters[0] = pointers["parameters_0"]
        args.readout_parameters[1] = pointers["parameters_1"]
        args.layer_output_adjoint[0] = pointers["adjoint_0"]
        args.layer_output_adjoint[1] = pointers["adjoint_1"]
        self._assign(args, "node_species", pointers["node_species"])
        self._assign(args, "node_energies", pointers["energies"])
        self._launch(
            self._function(record, f"symmetrix_mh1_{record['stage']}".encode()),
            self._params(self._struct_buffer(args)),
            self._grid(num_nodes),
        )

    def prepare_l0_radial_forward(self, preparation):
        """Upload Task-1 tables and allocate the focused factored workspace."""

        if not preparation["available"]:
            raise RuntimeError(
                "factored r0 is unavailable: " + preparation["unavailable_reason"]
            )
        if preparation["precision"] != self.precision:
            raise ValueError(
                "factored r0 preparation precision does not match the walk"
            )
        result = dict(preparation)
        coefficients = np.ascontiguousarray(
            preparation["table"]["_coefficients"], dtype=self.scalar_dtype
        )
        result["coefficients_ptr"] = self._alloc(coefficients)
        result["phi0_ptr"] = self._empty(self.scalar_dtype, preparation["phi0"].size)
        result["dphi0_ptr"] = self._empty(self.scalar_dtype, preparation["phi0"].size)
        result["dphi0_out"] = np.empty_like(preparation["phi0"])
        result["directed_ptr"] = self._empty(np.float64, 3 * preparation["num_edges"])
        result["directed_out"] = np.empty(
            3 * preparation["num_edges"], dtype=np.float64
        )
        result["density_ptr"] = self._empty(
            self.scalar_dtype, preparation["density"].size
        )
        # Copy destinations are preparation-owned too: the timed launch does
        # not allocate either device workspace or host result buffers.
        result["phi0_out"] = np.empty_like(preparation["phi0"])
        result["density_out"] = np.empty_like(preparation["density"])
        nodes = int(preparation["num_nodes"])
        _validate_l0_projection(preparation, preparation["_h0_pack"])
        q_values = []
        q_offset = 0
        descriptors = np.zeros(len(preparation["Q"]), dtype=_CUBLAS_DESCRIPTOR_DTYPE)
        for level, q in enumerate(preparation["Q"]):
            values = np.ascontiguousarray(q, dtype=self.scalar_dtype)
            rows_per_node = 2 * level + 1
            fields = descriptors["fields"][level]
            fields[:] = (
                int(preparation["level_offsets"][level]) // nodes,
                int(preparation["K0"]),
                0,
                int(preparation["pre_gate_offsets"][level]) // nodes,
                values.shape[1],
                0,
                rows_per_node,
                int(preparation["K0"]),
                values.shape[1],
                q_offset,
                0,
                -1,
                0,
                0,
            )
            descriptors["path_weight"][level] = 1.0
            q_values.append(values.reshape(-1))
            q_offset += values.size
        result["q_ptr"] = self._alloc(np.concatenate(q_values))
        result["projection_descriptors"] = descriptors.tobytes()
        result["pre_gate_out"] = np.empty_like(preparation["pre_gate"])
        qt_values = []
        qt_offset = 0
        reverse_descriptors = np.zeros(
            len(preparation["Q_transpose"]), dtype=_CUBLAS_DESCRIPTOR_DTYPE
        )
        for level, qt in enumerate(preparation["Q_transpose"]):
            values = np.ascontiguousarray(qt, dtype=self.scalar_dtype)
            rows_per_node = 2 * level + 1
            width = int(preparation["Q"][level].shape[1])
            fields = reverse_descriptors["fields"][level]
            fields[:] = (
                int(preparation["pre_gate_offsets"][level]) // nodes,
                width,
                0,
                int(preparation["level_offsets"][level]) // nodes,
                int(preparation["K0"]),
                0,
                rows_per_node,
                width,
                int(preparation["K0"]),
                qt_offset,
                0,
                -1,
                0,
                0,
            )
            reverse_descriptors["path_weight"][level] = 1.0
            qt_values.append(values.reshape(-1))
            qt_offset += values.size
        result["q_transpose_ptr"] = self._alloc(np.concatenate(qt_values))
        result["reverse_projection_descriptors"] = reverse_descriptors.tobytes()
        return result

    def project_l0_pre_gate(self, preparation, pre_gate_ptr):
        """Project Phi0 by Q through the existing M1 FP32 cuBLAS executor."""

        if self.precision != "float32":
            raise ValueError("SM120 factored h0 projection requires FP32")
        if self._cublas is None:
            from . import symmetrix as native

            self._cublas = native._Mh1CublasPhaseExecutor()
        self._cublas.run(
            preparation["projection_descriptors"],
            _PHASE_KIND_CUBLAS,
            "r0_forward",
            int(preparation["phi0_ptr"]),
            int(pre_gate_ptr),
            int(preparation["q_ptr"]),
            int(preparation["num_nodes"]),
            0,
        )
        self._sync()
        self._copy_out(pre_gate_ptr, preparation["pre_gate_out"])
        self.factored_h0_projection_count += 1
        return preparation["pre_gate_out"]

    def project_l0_phi0_adjoint(self, preparation, pre_gate_adjoint_ptr):
        """Compute dPhi0 through the existing M1 FP32 cuBLAS executor."""

        if self.precision != "float32":
            raise ValueError("SM120 factored h0 reverse projection requires FP32")
        if self._cublas is None:
            from . import symmetrix as native

            self._cublas = native._Mh1CublasPhaseExecutor()
        self._cublas.run(
            preparation["reverse_projection_descriptors"],
            _PHASE_KIND_CUBLAS,
            "r0_reverse",
            int(pre_gate_adjoint_ptr),
            int(preparation["dphi0_ptr"]),
            int(preparation["q_transpose_ptr"]),
            int(preparation["num_nodes"]),
            0,
        )
        self.factored_h0_reverse_projection_count += 1
        return int(preparation["dphi0_ptr"])

    def launch_l0_node_forward(self, record, num_nodes, pointers, preparation):
        """Run factored h0 phases, with a named legacy layout fallback."""

        try:
            if not preparation["available"]:
                raise ValueError(preparation["unavailable_reason"])
            _validate_l0_projection(preparation, preparation["_h0_pack"])
        except (KeyError, ValueError) as error:
            preparation["fallback"] = f"h0_forward_unfactored: {error}"
            self.factored_h0_fallback_count += 1
            return self._node_program_forward(record, num_nodes, pointers)
        self.project_l0_pre_gate(preparation, pointers["pre_gate"])
        return self._node_program_forward(record, num_nodes, pointers, factored=True)

    def launch_l0_node_reverse(self, record, num_nodes, pointers, preparation):
        """Run factored h0 reverse and Q^T, with a named legacy layout fallback."""

        if record["stage"] != "h0_reverse":
            raise ValueError("factored h0 reverse requires the h0_reverse record")
        try:
            if not preparation["available"]:
                raise ValueError(preparation["unavailable_reason"])
            _validate_l0_projection(preparation, preparation["_h0_pack"])
        except (KeyError, ValueError) as error:
            preparation["fallback"] = f"h0_reverse_unfactored: {error}"
            self.factored_h0_fallback_count += 1
            self._node_program_reverse(record, num_nodes, pointers, factored=False)
            return None
        self._node_program_reverse(record, num_nodes, pointers, factored=True)
        return self.project_l0_phi0_adjoint(preparation, pointers["pre_gate_adjoint"])

    def launch_l0_radial_forward(self, record, block_graph, harmonics_ptr, preparation):
        """Launch the real SM120 factored entry; never select a legacy fallback."""
        if record["stage"] != "r0_forward":
            raise ValueError("factored radial launch requires the r0_forward record")
        if int(block_graph["active_type_count"]) != int(preparation["T"]):
            raise ValueError(
                "factored r0 table active-type count does not match the graph"
            )
        # One helper call is one complete graph. Reset in place so repeated
        # launches do not double density; the kernel still accumulates blocks.
        self._check(
            self._cu.cuMemsetD8(
                preparation["density_ptr"], 0, preparation["density"].nbytes
            ),
            "cuMemsetD8(factored r0 density)",
        )
        args = _RadialForwardArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.num_nodes = block_graph["num_nodes"]
        args.num_edges = block_graph["num_edges"]
        args.active_type_count = block_graph["active_type_count"]
        args.radial = self._spline_struct(
            preparation["table"], preparation["coefficients_ptr"]
        )
        args.node_types = _int32_pointer(block_graph["node_types_ptr"])
        args.num_neigh = _int32_pointer(block_graph["num_neigh_ptr"])
        args.first_neigh = _int32_pointer(block_graph["first_neigh_ptr"])
        args.neigh_types = _int32_pointer(block_graph["neigh_types_ptr"])
        args.radius = _double_pointer(block_graph["radius_ptr"])
        self._assign(args, "harmonics_values", harmonics_ptr)
        args.neigh_indices = None
        args.neighbor_features = None
        args.output_mask = None
        self._assign(args, "node_density", preparation["density_ptr"])
        self._assign(args, "output", preparation["phi0_ptr"])
        # Descriptor-4 segmentation; the warp-per-node body reads it for its
        # grid.y source-type split, so an explicit None (absent split) is a
        # launch error rather than a NULL dereference.
        for field in ("type_offsets", "type_counts", "type_edges"):
            address = _declared_split_address(block_graph, field + "_ptr")
            if not address:
                raise ValueError(
                    "the factored r0 forward reads the pair-type split; "
                    f"block_graph['{field}_ptr'] must be a device pointer"
                )
            self._assign(args, field, address)
        threads = 256
        warps = threads // 32
        self._launch(
            self._function(record, b"symmetrix_mh1_r0_forward"),
            self._params(self._struct_buffer(args)),
            max(1, (int(block_graph["num_nodes"]) + warps - 1) // warps),
            threads=threads,
            grid_y=int(block_graph["active_type_count"]),
        )
        self.factored_r0_forward_launch_count += 1
        self._sync()
        self._copy_out(preparation["phi0_ptr"], preparation["phi0_out"])
        self._copy_out(preparation["density_ptr"], preparation["density_out"])
        return preparation["phi0_out"], preparation["density_out"]

    def launch_l0_radial_reverse(
        self, record, block_graph, harmonics_ptr, preparation, density_adjoint_ptr
    ):
        """Consume dPhi0 on SM120; emit directed forces and no source adjoint."""

        if record["stage"] != "r0_reverse":
            raise ValueError("factored radial reverse requires the r0_reverse record")
        source_args = _RadialSourceArgsV1()
        source_args.struct_size = ctypes.sizeof(source_args)
        source_args.num_nodes = block_graph["num_nodes"]
        source_args.num_edges = block_graph["num_edges"]
        source_args.active_type_count = block_graph["active_type_count"]
        source_args.radial = self._spline_struct(
            preparation["table"], preparation["coefficients_ptr"]
        )
        source_args.node_types = _int32_pointer(block_graph["node_types_ptr"])
        source_args.neigh_indices = _int32_pointer(block_graph["neigh_indices_ptr"])
        source_args.neigh_types = _int32_pointer(block_graph["neigh_types_ptr"])
        source_args.radius = _double_pointer(block_graph["radius_ptr"])
        source_args.receiver_offsets = _int32_pointer(block_graph["first_neigh_ptr"])
        self._assign(source_args, "output_adjoint", preparation["dphi0_ptr"])
        source_args.output_mask = None
        source_args.source_adjoint = None
        self._assign(source_args, "node_density_adjoint", density_adjoint_ptr)
        for field in ("type_offsets", "type_edges"):
            address = _declared_split_address(block_graph, field + "_ptr")
            if not address:
                raise ValueError(
                    f"factored r0 reverse requires the compact {field} "
                    "segmentation; the block graph declares no split"
                )
            self._assign(source_args, field, address)
        self._assign(
            source_args,
            "type_counts",
            _declared_split_address(block_graph, "type_counts_ptr"),
        )

        edge_args = _RadialEdgeArgsV1()
        edge_args.struct_size = ctypes.sizeof(edge_args)
        edge_args.coordinate_scalar_size = self.scalar_dtype.itemsize
        edge_args.coordinates_are_unit = 1
        edge_args.num_nodes = block_graph["num_nodes"]
        edge_args.num_edges = block_graph["num_edges"]
        edge_args.radial = source_args.radial
        edge_args.radius = source_args.radius
        self._assign(edge_args, "xyz", block_graph["xyz_ptr"])
        self._assign(edge_args, "harmonics_values", harmonics_ptr)
        edge_args.harmonics_gradients = None
        edge_args.neighbor_features = None
        self._assign(edge_args, "output_adjoint", preparation["dphi0_ptr"])
        self._assign(edge_args, "directed_forces", preparation["directed_ptr"])
        # Upstream `k_Phi0_reverse`: 2*NB threads in two groups, one block per
        # receiver, grid.y over the Task 1a source-type segmentation. The
        # emitted `__launch_bounds__(256)` is the upper bound for a 128-column
        # basis, not the launch width; report an oversized basis directly.
        basis_width = int(preparation["table"]["functions"]) - 1
        group_threads = 32 * ((basis_width + 31) // 32)
        if 2 * group_threads > 256:
            raise ValueError(
                f"factored r0 reverse basis width {basis_width} exceeds the "
                "emitted 256-thread launch bound"
            )
        self._check(
            self._cu.cuMemsetD8(
                preparation["directed_ptr"], 0, preparation["directed_out"].nbytes
            ),
            "cuMemsetD8(factored r0 directed forces)",
        )
        self._launch(
            self._function(record, b"symmetrix_mh1_r0_reverse"),
            self._params(
                self._struct_buffer(source_args), self._struct_buffer(edge_args)
            ),
            max(1, block_graph["num_nodes"]),
            threads=2 * group_threads,
            grid_y=int(block_graph["active_type_count"]),
        )
        self.factored_r0_reverse_launch_count += 1
        self._sync()
        self._copy_out(preparation["directed_ptr"], preparation["directed_out"])
        return None, preparation["directed_out"]

    def _radial_forward(self, record, table, coefficients_ptr, block_graph, pointers):
        args = _RadialForwardArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.num_nodes = block_graph["num_nodes"]
        args.num_edges = block_graph["num_edges"]
        args.active_type_count = block_graph["active_type_count"]
        args.radial = self._spline_struct(table, coefficients_ptr)
        args.node_types = _int32_pointer(block_graph["node_types_ptr"])
        args.num_neigh = _int32_pointer(block_graph["num_neigh_ptr"])
        args.first_neigh = _int32_pointer(block_graph["first_neigh_ptr"])
        args.neigh_indices = _int32_pointer(block_graph["neigh_indices_ptr"])
        args.neigh_types = _int32_pointer(block_graph["neigh_types_ptr"])
        args.radius = _double_pointer(block_graph["radius_ptr"])
        self._assign(args, "harmonics_values", pointers["harmonics"])
        self._assign(args, "neighbor_features", pointers["neighbor_features"])
        self._assign(args, "output_mask", pointers["output_mask"])
        self._assign(args, "node_density", pointers["density_out"])
        self._assign(args, "output", pointers["output"])
        for field in ("type_offsets", "type_counts", "type_edges"):
            self._assign(
                args, field, _declared_split_address(block_graph, field + "_ptr")
            )
        channels = int(record["topology"]["edge_channels"])
        threads = 32 * ((channels + 31) // 32)
        entry_stage = (
            "r0_forward_unfactored"
            if record["stage"] == "r0_forward"
            else record["stage"]
        )
        self._launch(
            self._function(record, f"symmetrix_mh1_{entry_stage}".encode()),
            self._params(self._struct_buffer(args)),
            max(1, block_graph["num_nodes"]),
            threads=threads,
        )

    def _radial_reverse(self, record, table, coefficients_ptr, source_args, edge_args):
        source_args.struct_size = ctypes.sizeof(source_args)
        edge_args.struct_size = ctypes.sizeof(edge_args)
        edge_args.coordinate_scalar_size = int(self.scalar_dtype.itemsize)
        edge_args.coordinates_are_unit = 1
        source_args.radial = self._spline_struct(table, coefficients_ptr)
        edge_args.radial = self._spline_struct(table, coefficients_ptr)
        # Receiver-owned: one block per receiver with one thread per edge
        # channel (warp-rounded, the rendered __launch_bounds__); the kernel
        # grid-strides over receivers, so the grid choice is schedule only.
        channels = int(record["topology"]["edge_channels"])
        entry_stage = (
            "r0_reverse_unfactored"
            if record["stage"] == "r0_reverse"
            else record["stage"]
        )
        self._launch(
            self._function(record, f"symmetrix_mh1_{entry_stage}".encode()),
            self._params(
                self._struct_buffer(source_args), self._struct_buffer(edge_args)
            ),
            min(_CUDA_GRID_X_LIMIT, max(1, source_args.num_nodes)),
            32 * ((channels + 31) // 32),
        )

    def _message_reverse(self, record, num_nodes, num_edges, pointers):
        args = _MessageReverseArgsV1()
        args.struct_size = ctypes.sizeof(args)
        args.num_nodes = num_nodes
        args.num_edges = num_edges
        args.neigh_indices = _int32_pointer(pointers["neigh_indices"])
        args.receiver_offsets = _int32_pointer(pointers["receiver_offsets"])
        self._assign(args, "input_1", pointers["input_1"])
        self._assign(args, "input_2", pointers["input_2"])
        self._assign(args, "weights", pointers["weights"])
        self._assign(args, "output_mask", pointers["output_mask"])
        self._assign(args, "output_adjoint", pointers["output_adjoint"])
        self._assign(args, "source_adjoint", pointers["source_adjoint"])
        self._assign(args, "weight_adjoint", pointers["weight_adjoint"])
        self._assign(args, "harmonics_adjoint", pointers["harmonics_adjoint"])
        self._launch(
            self._function(record, f"symmetrix_mh1_{record['stage']}".encode()),
            self._params(self._struct_buffer(args)),
            self._grid(num_nodes),
        )

    def _spline_struct(self, table, coefficients_ptr):
        spline = _RadialSplineV1()
        spline.struct_size = ctypes.sizeof(spline)
        spline.edge_types = int(table["edge_types"])
        spline.intervals = int(table["intervals"])
        spline.functions = int(table["functions"])
        spline.h = float(table["h"])
        spline.x0 = float(table["x0"])
        spline.coefficients = ctypes.c_void_p(coefficients_ptr)
        return spline

    # -- the h/r reverse launches the device walk --

    def _launch_h_reverse(self, record, pack, num_nodes, pointers):
        """One staged h reverse on device pointers; returns host outputs.

        ``pointers`` names the read-only inputs (device addresses) plus the
        prepared reverse panels. Returns the four adjoints as host arrays and
        the device addresses of the two the radial reverse consumes.
        """

        up_dimension = int(pack["linears"]["linear_up"]["output_dimension"])
        input_width = int(pack["linears"]["skip"]["input_dimension"])
        message_width = int(pack["linears"]["linear_1"]["input_dimension"])
        res_width = int(pack["linears"]["linear_res"]["output_dimension"])
        interaction_width = int(pack["linears"]["linear_2"]["output_dimension"])
        output_width = int(pack["product"]["output_dimension"])
        gated_width = int(pack["gate"]["output_dimension"])
        layer = int(get_stage_spec(record["stage"]).layer)
        widths = {
            "previous_layer_adjoint": num_nodes * input_width,
            "message_adjoint": num_nodes * message_width,
            "up_adjoint": num_nodes * up_dimension,
            "density_adjoint": num_nodes,
        }
        outputs = {
            name: self._alloc(np.full(count, self.scalar_sentinel, self.scalar_dtype))
            for name, count in widths.items()
        }
        launch = dict(pointers)
        launch.update(
            {
                "previous": outputs["previous_layer_adjoint"],
                "message_adjoint": outputs["message_adjoint"],
                "up_adjoint": outputs["up_adjoint"],
                "density_adjoint": outputs["density_adjoint"],
                "pre_gate_row": self._empty(self.scalar_dtype, num_nodes * res_width),
                "gated": self._empty(self.scalar_dtype, num_nodes * gated_width),
                "interaction_row": self._empty(
                    self.scalar_dtype, num_nodes * interaction_width
                ),
                "pre_gate_adjoint": self._empty(
                    self.scalar_dtype, num_nodes * res_width
                ),
                "gated_adjoint": self._empty(
                    self.scalar_dtype, num_nodes * gated_width
                ),
                "interaction_adjoint": self._empty(
                    self.scalar_dtype, num_nodes * interaction_width
                ),
                "contracted_adjoint": self._empty(
                    self.scalar_dtype, num_nodes * output_width
                ),
                "up_input_adjoint": (
                    0
                    if layer == 0
                    else self._empty(self.scalar_dtype, num_nodes * input_width)
                ),
                # The loader vestige no rendered body reads: a tiled packet
                # does not require it, an untiled one only needs it non-null.
                "density_path_values": self._empty(self.scalar_dtype, 1),
            }
        )
        self._node_program_reverse(record, num_nodes, launch)
        self._sync()
        host = {
            name: self._copy_out(
                outputs[name], np.empty(count, dtype=self.scalar_dtype)
            )
            for name, count in widths.items()
        }
        return host, outputs

    def _launch_r_reverse(self, record, interaction, scalars, pointers):
        """One radial reverse on device pointers.

        Returns the device source adjoint and the host directed forces.
        """

        num_nodes = int(scalars["num_nodes"])
        num_edges = int(scalars["num_edges"])
        extents = _radial_extents(interaction)
        source_width = extents["source_harmonics"] * extents["channels"]
        source_adj_ptr = self._empty(self.scalar_dtype, num_nodes * source_width)
        directed_ptr = self._empty(np.float64, 3 * num_edges)
        source_args = _RadialSourceArgsV1()
        source_args.num_nodes = num_nodes
        source_args.num_edges = num_edges
        source_args.active_type_count = int(scalars["active_type_count"])
        source_args.node_types = _int32_pointer(pointers["node_types"])
        source_args.neigh_indices = _int32_pointer(pointers["neigh_indices"])
        source_args.neigh_types = _int32_pointer(pointers["neigh_types"])
        source_args.receiver_offsets = _int32_pointer(pointers["receiver_offsets"])
        source_args.radius = _double_pointer(pointers["radius"])
        for field in ("type_offsets", "type_counts", "type_edges"):
            self._assign(source_args, field, _declared_split_address(pointers, field))
        source_args.output_adjoint = ctypes.c_void_p(pointers["output_adjoint"])
        source_args.output_mask = ctypes.c_void_p(pointers["output_mask"])
        source_args.node_density_adjoint = ctypes.c_void_p(
            pointers["node_density_adjoint"]
        )
        source_args.source_adjoint = ctypes.c_void_p(source_adj_ptr)
        edge_args = _RadialEdgeArgsV1()
        edge_args.num_nodes = num_nodes
        edge_args.num_edges = num_edges
        edge_args.xyz = ctypes.c_void_p(pointers["xyz"])
        edge_args.radius = _double_pointer(pointers["radius"])
        edge_args.harmonics_values = ctypes.c_void_p(pointers["harmonics_values"])
        edge_args.harmonics_gradients = None
        edge_args.neighbor_features = ctypes.c_void_p(pointers["neighbor_features"])
        edge_args.output_adjoint = ctypes.c_void_p(pointers["output_adjoint"])
        edge_args.directed_forces = ctypes.cast(
            ctypes.c_void_p(directed_ptr), ctypes.POINTER(ctypes.c_double)
        )
        table = {
            name: scalars[name]
            for name in ("edge_types", "intervals", "functions", "h", "x0")
        }
        self._radial_reverse(
            record, table, pointers["coefficients"], source_args, edge_args
        )
        self._sync()
        directed = np.empty(3 * num_edges, dtype=np.float64)
        self._copy_out(directed_ptr, directed)
        return source_adj_ptr, directed

    # -- the device walk ----------------------------------------------------

    def forward(self, graph_state, model_data, layouts):
        """The production walk's forward chain, launched on device.

        The graph state is the walk's canonical mapping (nodes/edges, types,
        receiver CSR, sources, radius, xyz, harmonics, tables, per-layer
        extents); the harmonics are the evaluator's own values (Ruling 45).
        Returns the host walk's forward result shape plus the per-layer
        state the reverse consumes.
        """

        num_nodes = int(graph_state["nodes"])
        global_types = graph_state["global_types"]
        num_neigh = np.asarray(graph_state["num_neigh"], dtype=np.int64)
        sources = np.asarray(graph_state["sources"], dtype=np.int64)
        radius = np.asarray(graph_state["radius"], dtype=np.float64)
        # Per-edge (edges, num_lm) view, like the host walk: the block loop
        # gathers `harmonics[edges]`, which must keep each edge's num_lm
        # values (a 1-D view would grab one scalar per edge and the kernel
        # would read its edge*num_lm offsets from a truncated buffer).
        harmonics = np.ascontiguousarray(
            np.asarray(graph_state["harmonics"], dtype=self.scalar_dtype).reshape(
                graph_state["harmonics_extent"]
            )
        )
        node_types = np.asarray(graph_state["node_types"], dtype=np.int32)
        neigh_types = np.asarray(graph_state["neigh_types"], dtype=np.int32)
        spline_node_types, spline_neigh_types = compact_spline_types(
            global_types, node_types, neigh_types
        )
        spline_node_ptr = self._alloc(spline_node_types)

        layer_input_host = embedding_layer_input(
            model_data, node_types, precision=self.precision
        )
        layer_input_ptr = self._alloc(layer_input_host)
        layer_outputs = []
        states = []
        reduced_arrays = _reduced_model_arrays(model_data)
        species = node_species_index(model_data, node_types)
        table_rows = len(model_data["model_indices"])
        h0_up_rows = np.asarray(
            reduced_arrays["h0_up"], dtype=self.scalar_dtype
        ).reshape(table_rows, -1)
        h0_residual = np.asarray(
            reduced_arrays["h0_residual"], dtype=self.scalar_dtype
        ).reshape(table_rows, -1)
        species_ptr = self._alloc(species)
        residual_ptr = self._alloc(h0_residual)
        # The pair-type segmentation is layer-independent: build one
        # (block, type pointers) table per evaluation and reuse it for both
        # layers, instead of recomputing per layer per block.
        block_type_split = []
        for block in receiver_blocks(num_neigh, STREAMED_EDGE_BLOCK_SIZE_DEVICE):
            block_type_offsets, block_type_counts, block_type_edges = type_segmentation(
                block["num_neigh"],
                spline_neigh_types[block["edge_indices"]],
                len(global_types),
            )
            block_type_split.append(
                (
                    block,
                    self._alloc(block_type_offsets),
                    self._alloc(block_type_counts),
                    self._alloc(block_type_edges),
                )
            )
        for layer in (0, 1):
            parameters, _ = packed_node_program_parameters(
                model_data,
                layer,
                precision=self.precision,
                reduced_arrays=reduced_arrays,
            )
            h_record = self._records[f"h{layer}_forward"]
            h_pack = node_program_pack(model_data, layer)
            parameters_ptr = self._alloc(parameters)
            try:
                tree = product_tree_payload(model_data, layer, precision=self.precision)
            except ValueError:
                tree = None
            product_weights_ptr = (
                self._alloc(
                    np.ascontiguousarray(
                        np.asarray(tree["weights"], dtype=self.scalar_dtype).reshape(-1)
                    )
                )
                if tree is not None
                else None
            )
            up_dimension = int(h_pack["linears"]["linear_up"]["output_dimension"])
            output_width = int(h_pack["product"]["output_dimension"])
            res_width = int(h_pack["linears"]["linear_res"]["output_dimension"])
            interaction_width = int(h_pack["linears"]["linear_2"]["output_dimension"])
            gated_width = int(h_pack["gate"]["output_dimension"])
            message_dim = int(graph_state["layers"][layer]["messages_extent"][1])
            mask_mul_ir = np.asarray(
                model_data["interactions"][layer]["conv_tp"]["output_mask"]["values"],
                dtype=self.scalar_dtype,
            )
            mask_ir_mul = mask_mul_ir[layouts[layer]["output"]].astype(
                self.scalar_dtype
            )
            mask_ptr = self._alloc(mask_ir_mul)

            # Layer 0's `up` is the reduced table row; layer 1 keeps the
            # Ruling-40 linear_up interlude, now the composed H1_weights GEMM
            # plus the species H1_bias on l = 0. The h1 skip is folded into
            # the composed tables, so no skip slab is seeded on either layer.
            if layer == 0:
                up_ptr = self._alloc(
                    np.ascontiguousarray(h0_up_rows[species].reshape(-1))
                )
                skip_block_ptr = self._empty(
                    self.scalar_dtype, num_nodes * output_width
                )
            else:
                h1_bias_rows = np.asarray(
                    reduced_arrays["H1_bias"], dtype=self.scalar_dtype
                ).reshape(table_rows, -1)
                h1_bias_ptr = self._alloc(
                    np.ascontiguousarray(h1_bias_rows.reshape(-1))
                )
                up_ptr = self._alloc(
                    np.full(
                        num_nodes * up_dimension,
                        self.scalar_sentinel,
                        dtype=self.scalar_dtype,
                    )
                )
                self._launch_up_interlude(
                    h_record,
                    layer_input_ptr,
                    parameters_ptr,
                    h1_bias_ptr,
                    species_ptr,
                    up_ptr,
                    num_nodes,
                )
                skip_block_ptr = self._empty(
                    self.scalar_dtype, num_nodes * output_width
                )
            # Sentinel probe: no forward phase may write its read-only up input.
            probe_up_ptr = self._alloc(
                np.full(
                    num_nodes * up_dimension,
                    self.scalar_sentinel,
                    dtype=self.scalar_dtype,
                )
            )
            zero_messages_ptr = self._empty(self.scalar_dtype, num_nodes * message_dim)
            zero_density_ptr = self._empty(self.scalar_dtype, num_nodes)
            self._node_program_forward(
                h_record,
                num_nodes,
                {
                    "layer_input": layer_input_ptr,
                    "messages": zero_messages_ptr,
                    "node_density": zero_density_ptr,
                    "parameters": parameters_ptr,
                    "up": probe_up_ptr,
                    "pre_gate": self._empty(self.scalar_dtype, num_nodes * res_width),
                    "interaction_output": self._empty(
                        self.scalar_dtype, num_nodes * interaction_width
                    ),
                    "layer_output": self._empty(
                        self.scalar_dtype, num_nodes * output_width
                    ),
                    "gated": self._empty(self.scalar_dtype, num_nodes * gated_width),
                    "skip_block": skip_block_ptr,
                    "contracted": self._empty(
                        self.scalar_dtype, num_nodes * output_width
                    ),
                    "residual_output": (
                        self._empty(self.scalar_dtype, num_nodes * res_width)
                        if layer != 0
                        else None
                    ),
                    "node_species": species_ptr,
                    "product_weights": product_weights_ptr,
                    "product_num_m": int(tree["num_m"]) if tree is not None else 0,
                    "product_channels": (
                        int(tree["channels"]) if tree is not None else 0
                    ),
                    "product_species": (
                        len(tree["weights"]) if tree is not None else 0
                    ),
                    "h0_residual": residual_ptr if layer == 0 else None,
                    "h0_residual_width": (
                        int(h0_residual.shape[1]) if layer == 0 else 0
                    ),
                },
            )
            self._sync()
            interlude_up = np.empty(num_nodes * up_dimension, dtype=self.scalar_dtype)
            self._copy_out(up_ptr, interlude_up)
            probe_up = np.empty(num_nodes * up_dimension, dtype=self.scalar_dtype)
            self._copy_out(probe_up_ptr, probe_up)
            assert np.array_equal(
                probe_up,
                np.full(
                    num_nodes * up_dimension,
                    self.scalar_sentinel,
                    dtype=self.scalar_dtype,
                ),
            ), f"layer {layer} device h forward wrote its read-only up input"

            # The live r producer over the device streamed blocks.
            messages = np.zeros(num_nodes * message_dim, dtype=self.scalar_dtype)
            densities = np.zeros(num_nodes, dtype=self.scalar_dtype)
            table = dict(graph_state["tables"][layer])
            coefficients = np.ascontiguousarray(
                table["coefficients"], dtype=self.scalar_dtype
            )
            coefficients_ptr = self._alloc(coefficients)
            for (
                block,
                block_type_offsets_ptr,
                block_type_counts_ptr,
                block_type_edges_ptr,
            ) in block_type_split:
                edges = block["edge_indices"]
                neigh_types_ptr = self._alloc(spline_neigh_types[edges])
                neigh_indices_ptr = self._alloc(sources[edges].astype(np.int32))
                block_radius_ptr = self._alloc(radius[edges])
                num_neigh_ptr = self._alloc(
                    np.asarray(block["num_neigh"], dtype=np.int32)
                )
                first_neigh_ptr = self._alloc(
                    np.asarray(block["first_neigh"], dtype=np.int32)
                )
                scratch_ptr = self._empty(self.scalar_dtype, num_nodes * message_dim)
                density_ptr = self._empty(self.scalar_dtype, num_nodes)
                self._radial_forward(
                    self._records[f"r{layer}_forward"],
                    table,
                    coefficients_ptr,
                    {
                        "num_nodes": num_nodes,
                        "num_edges": int(block["num_edges"]),
                        "active_type_count": len(global_types),
                        "node_types_ptr": spline_node_ptr,
                        "num_neigh_ptr": num_neigh_ptr,
                        "first_neigh_ptr": first_neigh_ptr,
                        "neigh_indices_ptr": neigh_indices_ptr,
                        "neigh_types_ptr": neigh_types_ptr,
                        "radius_ptr": block_radius_ptr,
                        "type_offsets_ptr": block_type_offsets_ptr,
                        "type_counts_ptr": block_type_counts_ptr,
                        "type_edges_ptr": block_type_edges_ptr,
                    },
                    {
                        "harmonics": self._alloc(harmonics[edges]),
                        "neighbor_features": up_ptr,
                        "output_mask": mask_ptr,
                        "density_out": density_ptr,
                        "output": scratch_ptr,
                    },
                )
                self._sync()
                scratch = np.empty(num_nodes * message_dim, dtype=self.scalar_dtype)
                self._copy_out(scratch_ptr, scratch)
                density_piece = np.empty(num_nodes, dtype=self.scalar_dtype)
                self._copy_out(density_ptr, density_piece)
                # The host walk's per-block composition (the oracle's own
                # association, Ruling 47): every block stores the whole
                # l-major message tensor the h stage consumes.
                messages += scratch
                densities += density_piece

            # h forward on the walk's own messages and densities.
            messages_ptr = self._alloc(messages)
            densities_ptr = self._alloc(densities)
            layer_output_ptr = self._alloc(
                np.full(
                    num_nodes * output_width,
                    self.scalar_sentinel,
                    dtype=self.scalar_dtype,
                )
            )
            # The forward's retained seam: the device pointers stay live for
            # the reverse (the upstream A/X/Tg reuse), so the reverse reads
            # these rows instead of recomputing them.
            pre_gate_ptr = self._empty(self.scalar_dtype, num_nodes * res_width)
            interaction_output_ptr = self._empty(
                self.scalar_dtype, num_nodes * interaction_width
            )
            self._node_program_forward(
                h_record,
                num_nodes,
                {
                    "layer_input": layer_input_ptr,
                    "messages": messages_ptr,
                    "node_density": densities_ptr,
                    "parameters": parameters_ptr,
                    "up": up_ptr,
                    "pre_gate": pre_gate_ptr,
                    "interaction_output": interaction_output_ptr,
                    "layer_output": layer_output_ptr,
                    "gated": self._empty(self.scalar_dtype, num_nodes * gated_width),
                    "skip_block": skip_block_ptr,
                    "contracted": self._empty(
                        self.scalar_dtype, num_nodes * output_width
                    ),
                    "residual_output": (
                        self._empty(self.scalar_dtype, num_nodes * res_width)
                        if layer != 0
                        else None
                    ),
                    "node_species": species_ptr,
                    "product_weights": product_weights_ptr,
                    "product_num_m": int(tree["num_m"]) if tree is not None else 0,
                    "product_channels": (
                        int(tree["channels"]) if tree is not None else 0
                    ),
                    "product_species": (
                        len(tree["weights"]) if tree is not None else 0
                    ),
                    "h0_residual": residual_ptr if layer == 0 else None,
                    "h0_residual_width": (
                        int(h0_residual.shape[1]) if layer == 0 else 0
                    ),
                },
            )
            self._sync()
            stage_up = np.empty(num_nodes * up_dimension, dtype=self.scalar_dtype)
            self._copy_out(up_ptr, stage_up)
            # The real phased h launch consumes but never rewrites `up`.
            assert np.array_equal(stage_up, interlude_up)
            layer_output = np.empty(num_nodes * output_width, dtype=self.scalar_dtype)
            self._copy_out(layer_output_ptr, layer_output)
            layer_outputs.append(layer_output)
            states.append(
                {
                    "up": interlude_up,
                    "messages": messages,
                    "densities": densities,
                    # Live device pointers: the reverse consumes the
                    # forward-retained seam (no recompute).
                    "pre_gate_ptr": pre_gate_ptr,
                    "interaction_output_ptr": interaction_output_ptr,
                }
            )
            layer_input_ptr = self._alloc(layer_output)

        # One readout launch covers both layers; the composed tables carry the
        # model scale, so the tail adds the reduced per-species shift unscaled.
        readout_pack, readout_tensors = packed_readout_tensors(
            model_data, layer_outputs, species, precision=self.precision
        )
        widths = [
            int(readout_pack["layers"][index]["linear"]["input_dimension"])
            for index in (0, 1)
        ]
        energies_ptr = self._empty(np.float64, num_nodes)
        adjoint0_ptr = self._empty(self.scalar_dtype, num_nodes * widths[0])
        adjoint1_ptr = self._empty(self.scalar_dtype, num_nodes * widths[1])
        self._readout(
            self._records["readout"],
            num_nodes,
            readout_tensors["energy_scale"],
            {
                "layer_output_0": self._alloc(readout_tensors["layer_output"][0]),
                "layer_output_1": self._alloc(readout_tensors["layer_output"][1]),
                "parameters_0": self._alloc(readout_tensors["parameters"][0]),
                "parameters_1": self._alloc(readout_tensors["parameters"][1]),
                "node_species": species_ptr,
                "adjoint_0": adjoint0_ptr,
                "adjoint_1": adjoint1_ptr,
                "energies": energies_ptr,
            },
        )
        self._sync()
        energies_unscaled = np.empty(num_nodes, dtype=np.float64)
        self._copy_out(energies_ptr, energies_unscaled)
        adjoint0 = np.empty(num_nodes * widths[0], dtype=self.scalar_dtype)
        self._copy_out(adjoint0_ptr, adjoint0)
        adjoint1 = np.empty(num_nodes * widths[1], dtype=self.scalar_dtype)
        self._copy_out(adjoint1_ptr, adjoint1)

        atomic = np.asarray(model_data["atomic_energies"]["values"], dtype=np.float64)
        scale = float(
            self.scalar_dtype.type(model_data["scale_shift"]["scale"]["values"][0])
        )
        shift = np.asarray(
            reduced_arrays["atomic_energy_shift"], dtype=np.float64
        ).reshape(-1)
        energies = atomic[node_types] + shift[species] + energies_unscaled
        return {
            "layer_outputs": layer_outputs,
            "energies": energies,
            "scale": scale,
            "shift": shift,
            "readout": {
                "pack": readout_pack,
                "tensors": readout_tensors,
                "adjoints": (adjoint0, adjoint1),
            },
            "states": states,
        }

    def reverse(
        self,
        graph_state,
        model_data,
        forward,
        layouts,
        preparation=None,
    ):
        """The production walk's reverse chain, launched on device.

        Returns the directed per-edge forces (float64) in the graph's edge
        order - the same buffer the host walk's reverse produces.
        """

        num_nodes = int(graph_state["nodes"])
        num_edges = int(graph_state["edges"])
        sources = np.asarray(graph_state["sources"], dtype=np.int64)
        radius = np.asarray(graph_state["radius"], dtype=np.float64)
        harmonics = np.ascontiguousarray(
            np.asarray(graph_state["harmonics"], dtype=self.scalar_dtype).reshape(-1)
        )
        node_types = np.asarray(graph_state["node_types"], dtype=np.int32)
        neigh_types = np.asarray(graph_state["neigh_types"], dtype=np.int32)
        spline_node_types, spline_neigh_types = compact_spline_types(
            graph_state["global_types"], node_types, neigh_types
        )
        neigh_indices_ptr = self._alloc(sources.astype(np.int32))
        receiver_offsets = np.zeros(num_nodes + 1, dtype=np.int32)
        receiver_offsets[1:] = np.cumsum(
            np.asarray(graph_state["num_neigh"], dtype=np.int64)
        )
        receiver_offsets_ptr = self._alloc(receiver_offsets)
        radius_ptr = self._alloc(radius)
        harmonics_ptr = self._alloc(harmonics)
        spline_node_ptr = self._alloc(spline_node_types)
        spline_neigh_ptr = self._alloc(spline_neigh_types)
        reverse_type_offsets, reverse_type_counts, reverse_type_edges = (
            type_segmentation(
                np.asarray(graph_state["num_neigh"], dtype=np.int64),
                spline_neigh_types,
                len(graph_state["global_types"]),
            )
        )
        reverse_type_offsets_ptr = self._alloc(reverse_type_offsets)
        reverse_type_counts_ptr = self._alloc(reverse_type_counts)
        reverse_type_edges_ptr = self._alloc(reverse_type_edges)
        reverse_species = node_species_index(model_data, node_types)
        reverse_residual = np.asarray(
            _reduced_model_arrays(model_data)["h0_residual"],
            dtype=self.scalar_dtype,
        ).reshape(len(model_data["model_indices"]), -1)
        reverse_species_ptr = self._alloc(reverse_species)
        reverse_residual_ptr = self._alloc(reverse_residual)
        # The reverse edge arm's `coordinates_are_unit` ABI consumes UNIT
        # vectors: the flat displacements reshaped per edge BEFORE the
        # division (the Task-5 review's broadcast defect).
        xyz_units = (
            (
                np.asarray(graph_state["xyz"], dtype=np.float64).reshape(num_edges, 3)
                / np.asarray(graph_state["radius"], dtype=np.float64)[:, None]
            )
            .astype(self.scalar_dtype)
            .reshape(-1)
        )
        xyz_ptr = self._alloc(xyz_units)

        directed = np.zeros(3 * num_edges, dtype=np.float64)
        previous = forward["readout"]["adjoints"][1]
        readout_layer0_adjoint = forward["readout"]["adjoints"][0]
        reduced_arrays = _reduced_model_arrays(model_data)
        for layer in (1, 0):
            parameters, _ = packed_node_program_parameters(
                model_data,
                layer,
                precision=self.precision,
                reduced_arrays=reduced_arrays,
            )
            h_pack = node_program_pack(model_data, layer)
            state = forward["states"][layer]
            input_width = int(h_pack["linears"]["skip"]["input_dimension"])
            mask_mul_ir = np.asarray(
                model_data["interactions"][layer]["conv_tp"]["output_mask"]["values"],
                dtype=self.scalar_dtype,
            )
            mask_ir_mul = mask_mul_ir[layouts[layer]["output"]].astype(
                self.scalar_dtype
            )
            mask_ptr = self._alloc(mask_ir_mul)
            parameters_ptr = self._alloc(parameters)
            try:
                tree = product_tree_payload(model_data, layer, precision=self.precision)
            except ValueError:
                tree = None
            product_weights_ptr = (
                self._alloc(
                    np.ascontiguousarray(
                        np.asarray(tree["weights"], dtype=self.scalar_dtype).reshape(-1)
                    )
                )
                if tree is not None
                else None
            )
            panels = (
                preparation.reverse_panels(layer)
                if preparation is not None
                else reverse_panel_parameters(h_pack, parameters, dtype=self.precision)
            )
            panels_ptr, panel_count = self._reverse_panel_allocation(
                model_data, layer, panels
            )
            previous_ptr = self._alloc(np.asarray(previous, dtype=self.scalar_dtype))

            # The staged h reverse: ONE post+pre launch.
            h_record = self._records[f"h{layer}_reverse"]
            h_outputs, h_pointers = self._launch_h_reverse(
                h_record,
                h_pack,
                num_nodes,
                {
                    "up": self._alloc(state["up"]),
                    "messages": self._alloc(state["messages"]),
                    "node_density": self._alloc(state["densities"]),
                    "layer_output_adjoint": previous_ptr,
                    "parameters": parameters_ptr,
                    "product_weights": product_weights_ptr,
                    "node_species": reverse_species_ptr,
                    "retained_pre_gate": state["pre_gate_ptr"],
                    "retained_interaction_output": state["interaction_output_ptr"],
                    "prepared_reverse_weights": panels_ptr,
                    "prepared_reverse_weights_count": panel_count,
                    **(
                        {
                            "h0_residual": reverse_residual_ptr,
                            "h0_residual_width": int(reverse_residual.shape[1]),
                        }
                        if layer == 0
                        else {}
                    ),
                },
            )
            message_adj_ptr = h_pointers["message_adjoint"]
            density_adj_ptr = h_pointers["density_adjoint"]
            h_previous = h_outputs["previous_layer_adjoint"]
            if layer == 0:
                # Ruling 24: no previous-layer adjoint is written. The
                # layer-0 residual transpose now runs (M2.4 Task 3) so the
                # retained-seam density dot can use it, but it propagates no
                # further and up_input_adjoint stays unwritten.
                assert (h_previous == self.scalar_sentinel).all()

            # The m reverse with a zero output adjoint: the superseded UVU
            # contribution must stay exactly zero in all three adjoints
            # (Ruling 38 amended).
            interaction_m = _message_render_payload(model_data, layer)["interaction"]
            extents_m = _message_extents(interaction_m)
            m_source_ptr = self._empty(
                self.scalar_dtype, num_nodes * extents_m["input_1"]
            )
            m_weight_ptr = self._empty(
                self.scalar_dtype, num_edges * extents_m["weight"]
            )
            m_harmonics_ptr = self._empty(
                self.scalar_dtype, num_edges * extents_m["input_2"]
            )
            self._message_reverse(
                self._records[f"m{layer}_reverse"],
                num_nodes,
                num_edges,
                {
                    "neigh_indices": neigh_indices_ptr,
                    "receiver_offsets": receiver_offsets_ptr,
                    "input_1": self._empty(
                        self.scalar_dtype, num_nodes * extents_m["input_1"]
                    ),
                    "input_2": self._empty(
                        self.scalar_dtype, num_edges * extents_m["input_2"]
                    ),
                    "weights": self._empty(
                        self.scalar_dtype, num_edges * extents_m["weight"]
                    ),
                    "output_mask": mask_ptr,
                    "output_adjoint": self._empty(
                        self.scalar_dtype, num_nodes * extents_m["output"]
                    ),
                    "source_adjoint": m_source_ptr,
                    "weight_adjoint": m_weight_ptr,
                    "harmonics_adjoint": m_harmonics_ptr,
                },
            )
            self._sync()
            m_source = np.empty(
                num_nodes * extents_m["input_1"], dtype=self.scalar_dtype
            )
            self._copy_out(m_source_ptr, m_source)
            m_weight = np.empty(
                num_edges * extents_m["weight"], dtype=self.scalar_dtype
            )
            self._copy_out(m_weight_ptr, m_weight)
            m_harmonics = np.empty(
                num_edges * extents_m["input_2"], dtype=self.scalar_dtype
            )
            self._copy_out(m_harmonics_ptr, m_harmonics)
            assert (m_source == 0.0).all()
            assert (m_weight == 0.0).all()
            assert (m_harmonics == 0.0).all()

            # The live spline R reverse: source arm + edge arm in one launch.
            interaction_r = _radial_render_payload(model_data, layer)["interaction"]
            table = graph_state["tables"][layer]
            coefficients = np.ascontiguousarray(
                table["coefficients"], dtype=self.scalar_dtype
            )
            r_record = self._records[f"r{layer}_reverse"]
            r_scalars = {
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "active_type_count": len(graph_state["global_types"]),
                "global_spline_types": [
                    int(value) for value in graph_state["global_types"]
                ],
                "edge_types": int(table["edge_types"]),
                "intervals": int(table["intervals"]),
                "functions": int(table["functions"]),
                "h": float(table["h"]),
                "x0": float(table["x0"]),
            }
            source_adj_ptr, layer_directed = self._launch_r_reverse(
                r_record,
                interaction_r,
                r_scalars,
                {
                    "node_types": spline_node_ptr,
                    "neigh_indices": neigh_indices_ptr,
                    "neigh_types": spline_neigh_ptr,
                    "receiver_offsets": receiver_offsets_ptr,
                    "type_offsets": reverse_type_offsets_ptr,
                    "type_counts": reverse_type_counts_ptr,
                    "type_edges": reverse_type_edges_ptr,
                    "radius": radius_ptr,
                    "xyz": xyz_ptr,
                    "harmonics_values": harmonics_ptr,
                    "neighbor_features": self._alloc(state["up"]),
                    "output_adjoint": message_adj_ptr,
                    "output_mask": mask_ptr,
                    "node_density_adjoint": density_adj_ptr,
                    "coefficients": self._alloc(coefficients),
                },
            )
            directed += layer_directed
            if layer == 1:
                # Reuse the h1 reverse's masked-transposed linear_up panels;
                # only the source and correction addresses differ from h reverse.
                correction_ptr = self._empty(self.scalar_dtype, num_nodes * input_width)
                self._launch_fold(
                    self._records["h1_reverse"],
                    source_adj_ptr,
                    panels_ptr,
                    correction_ptr,
                    num_nodes,
                    parameters_ptr,
                )
                self._sync()
                correction = np.empty(num_nodes * input_width, dtype=self.scalar_dtype)
                self._copy_out(correction_ptr, correction)
                previous = np.asarray(
                    readout_layer0_adjoint + h_previous + correction,
                    dtype=self.scalar_dtype,
                )
            else:
                previous = None
        return {"directed": directed}


def device_walk_energies_forces(
    graph_state,
    model_data,
    records,
    layouts,
    *,
    precision="float32",
    preparation=None,
):
    """One full device walk; returns energies, directed forces, and the
    stress the calculator's own reduction provides (Ruling 59b)."""

    walker = Mh1DeviceWalk(records, precision=precision)
    try:
        forward = walker.forward(graph_state, model_data, layouts)
        reverse = walker.reverse(
            graph_state,
            model_data,
            forward,
            layouts,
            preparation=preparation,
        )
    finally:
        walker.close()
    return forward, reverse


__all__ += ["device_walk_energies_forces", "reduce_stress"]
