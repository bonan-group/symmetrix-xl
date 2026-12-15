"""Per-stage FD self-gradient checks for the MH1 node-program stages (R69b).

M4 Task 12 promotes the per-stage finite-difference proof from ad-hoc
qualification to the regular suite. The MH1 pipeline's reverse stages are:

* the r (spline) stage — proved by ``test_mh1_pipeline_walk.py::
  test_reverse_walk_is_the_gradient_of_the_staged_forward`` (M3's FD
  self-gradient proof, kept as the r-stage's check);
* the m (message) reverse — launched with a zero output adjoint and required
  to leave its three adjoints exactly zero (Ruling 38 amended), a stricter
  check than FD;
* the h (node-program) stage — this module: every emitted linear and product
  forward/reverse pair is FD-checked in isolation, so a divergence in one
  stage's adjoint cannot hide behind the composed walk's tolerance.

The stage text is the *production* native H-stage renderer's, compiled once
per session; the probes call the emitted ``static inline`` owners directly.
Everything is deterministic: fixed parameters, fixed seed vectors, central
differences with a fixed step.

Tolerance envelope: the emitted chain is float32 with a fused multiply-add
order of the caller's data; central differences at ``eps = 1e-2`` carry an
``O(eps^2)`` truncation term and a ``~6e-8/eps`` quantization term, i.e. a
worst case of a few 1e-6 relative. The band below is ``2e-4`` relative to the
scale of the adjoint (measured residual is under 1e-5 for these fixtures),
which is ~20x the measured class and still far below a real sign/shape error.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import symmetrix  # noqa: F401  (imports the native module)
from symmetrix.mace_nonlinear_execution_contract import (
    make_execution_mh1_v4_contract,
)
from symmetrix.mh1_pipeline_projection import qualified_tree_plan
from symmetrix.mh1_pipeline_stages import (
    get_stage_spec,
    render_mh1_pipeline_stage,
)

TEST_DIRECTORY = Path(__file__).resolve().parent
if str(TEST_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(TEST_DIRECTORY))

from test_execution_mh1_contract import (  # noqa: E402
    mh1_definition,
    mh1_node_definition,
)

ABI_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "symmetrix" / "source" / "symmetrix"
)
EPS = 1.0e-2
RELATIVE_BAND = 2.0e-4
LINEAR_PARAMETER_COUNT = 6
PRODUCT_INPUT_COMPONENTS = 16
PRODUCT_OUTPUT_COMPONENTS = 1
PRODUCT_CONTRACTED_COMPONENTS = 1
PRODUCT_COEFFICIENT_COUNT = 3


def _with_native_tree_payload(model):
    """Attach native B/M tables; folded contractions are not tree payloads."""

    model["atomic_numbers"] = [1]
    for layer, product in enumerate(model["products"]):
        plan = qualified_tree_plan(product["symmetric_contractions"])
        assert plan is not None
        rng = np.random.default_rng(20261206 + layer)
        weights = rng.uniform(-0.5, 0.5, size=(1, int(plan["num_m"]), 1)).astype(
            np.float32
        )
        model[f"B{layer}_spec"] = [list(row) for row in plan["products"]]
        model[f"B{layer}_coefficients"] = list(plan["coefficients"])
        model[f"M{layer}_spec"] = [list(row) for row in plan["basis"]]
        model[f"M{layer}_weights"] = weights.tolist()
    return model


LINEAR_FORWARD_PROBE = r"""
extern "C" void linear_up_forward(
    const float* input, const float* parameters, float* output)
{
    // One node: the Host entry's own flat l-major helper.
    mh1_node_program_linear_up_forward_rows(input, 1, parameters, output);
}
"""

LINEAR_REVERSE_PROBE = r"""
extern "C" void linear_up_reverse(
    const float* output_adjoint, const float* parameters, float* input_adjoint)
{
    mh1_node_program_linear_up_reverse_rows(
        output_adjoint, 1, parameters, input_adjoint);
}
"""

PRODUCT_FORWARD_PROBE = r"""
extern "C" void product_forward(
    const float* input, const float* weights, const std::int32_t* species,
    float* output)
{
    // M2.2: the contracted tensor IS the product output; the product linear
    // and the h1 skip no longer exist as stage helpers.
    mh1_node_program_product_forward_rows(input, weights, species, 1, output);
}
"""

PRODUCT_REVERSE_PROBE = r"""
extern "C" void product_reverse(
    const float* input, const float* output_adjoint, const float* weights,
    const std::int32_t* species, float* input_adjoint)
{
    mh1_node_program_product_reverse_rows(
        input, output_adjoint, weights, species, 1, input_adjoint);
}
"""


@pytest.fixture(scope="module")
def stage_library(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the stage FD checks")
    base = mh1_definition._get_wrapped_function()()
    model = _with_native_tree_payload(mh1_node_definition._get_wrapped_function()(base))
    contract = make_execution_mh1_v4_contract(model)
    layer = contract["node_program"]["layers"][1]
    assert (
        layer["linears"]["linear_up"]["runtime_parameters"]["parameter_count"]
        == LINEAR_PARAMETER_COUNT
    )
    product = layer["product"]
    assert product["dimensions"] == {
        "channels": 1,
        "angular": PRODUCT_INPUT_COMPONENTS,
        "input": PRODUCT_INPUT_COMPONENTS,
        "output": PRODUCT_OUTPUT_COMPONENTS,
    }
    assert product["runtime_coefficient_count"] == PRODUCT_COEFFICIENT_COUNT
    # M2.2: the contracted tensor IS the product output; the separate product
    # linear (and its parameter pack) no longer has a stage helper.
    assert product["dimensions"]["output"] == PRODUCT_CONTRACTED_COMPONENTS
    directory = tmp_path_factory.mktemp("mh1-stage-fd")

    def render(stage):
        return render_mh1_pipeline_stage(
            model,
            stage,
            variant=get_stage_spec(stage).variants[0],
            artifact_id=f"mh1-stage-fd-{stage}",
            target="host",
        )

    sources = {
        "linear_forward": render("h1_forward") + LINEAR_FORWARD_PROBE,
        "linear_reverse": render("h1_reverse") + LINEAR_REVERSE_PROBE,
        "product_forward": render("h1_forward") + PRODUCT_FORWARD_PROBE,
        "product_reverse": render("h1_reverse") + PRODUCT_REVERSE_PROBE,
    }
    libraries = {}
    for name, source_text in sources.items():
        source = directory / f"{name}-stages.cpp"
        library = directory / f"{name}-stages.so"
        source.write_text(source_text, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O1",
                "-shared",
                "-fPIC",
                "-I",
                str(ABI_DIRECTORY),
                str(source),
                "-o",
                str(library),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        libraries[name] = ctypes.CDLL(str(library))
    return SimpleNamespace(
        linear_up_forward=libraries["linear_forward"].linear_up_forward,
        linear_up_reverse=libraries["linear_reverse"].linear_up_reverse,
        product_forward=libraries["product_forward"].product_forward,
        product_reverse=libraries["product_reverse"].product_reverse,
        product_weights=np.asarray(model["M1_weights"], dtype=np.float32).reshape(-1),
        product_species=np.zeros(1, dtype=np.int32),
    )


def _pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _relative_residual(
    projection: float, finite_difference: float, scale: float
) -> float:
    return abs(projection - finite_difference) / max(1.0, scale)


def _linear_parameters(count: int) -> np.ndarray:
    """A deterministic parameter vector with non-degenerate weights."""

    rng = np.random.default_rng(20261118)
    parameters = rng.uniform(-0.5, 0.5, size=count).astype(np.float32)
    # The trailing output-mask segment must be a real mask, not noise.
    parameters[-4:] = np.asarray([1.0, 0.75, 0.5, 1.0], dtype=np.float32)
    return parameters


def test_h_stage_linear_forward_reverse_fd(stage_library):
    """The linear forward/reverse pair is FD self-consistent per element."""

    stage_library.linear_up_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    stage_library.linear_up_reverse.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    dimension = 4
    weights = _linear_parameters(LINEAR_PARAMETER_COUNT)
    rng = np.random.default_rng(7)
    input_values = rng.uniform(-1.0, 1.0, size=dimension).astype(np.float32)
    weight = rng.uniform(-1.0, 1.0, size=dimension).astype(np.float32)

    def forward(values: np.ndarray) -> float:
        out = np.zeros(dimension, dtype=np.float32)
        stage_library.linear_up_forward(
            _pointer(values), _pointer(weights), _pointer(out)
        )
        return float(np.dot(out.astype(np.float64), weight.astype(np.float64)))

    adjoint = np.zeros(dimension, dtype=np.float32)
    stage_library.linear_up_reverse(
        _pointer(weight), _pointer(weights), _pointer(adjoint)
    )
    scale = float(np.abs(adjoint).max())
    for index in range(dimension):
        plus = input_values.copy()
        minus = input_values.copy()
        plus[index] += np.float32(EPS)
        minus[index] -= np.float32(EPS)
        finite_difference = (forward(plus) - forward(minus)) / (2.0 * EPS)
        residual = _relative_residual(float(adjoint[index]), finite_difference, scale)
        assert residual <= RELATIVE_BAND, (
            f"linear stage reverse is not the gradient of its forward at "
            f"input {index}: {adjoint[index]} vs {finite_difference}"
        )


def test_product_stage_forward_reverse_fd(stage_library):
    """The product contract forward and its input adjoint are FD-consistent."""

    stage_library.product_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    stage_library.product_reverse.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    output_components = PRODUCT_OUTPUT_COMPONENTS
    rng = np.random.default_rng(11)
    input_values = rng.uniform(-1.0, 1.0, size=PRODUCT_INPUT_COMPONENTS).astype(
        np.float32
    )
    species_pointer = stage_library.product_species.ctypes.data_as(
        ctypes.POINTER(ctypes.c_int32)
    )
    weight = rng.uniform(-1.0, 1.0, size=output_components).astype(np.float32)

    def forward(values: np.ndarray) -> float:
        out = np.zeros(output_components, dtype=np.float32)
        stage_library.product_forward(
            _pointer(values),
            _pointer(stage_library.product_weights),
            species_pointer,
            _pointer(out),
        )
        return float(np.dot(out.astype(np.float64), weight.astype(np.float64)))

    input_adjoint = np.zeros(PRODUCT_INPUT_COMPONENTS, dtype=np.float32)
    stage_library.product_reverse(
        _pointer(input_values),
        _pointer(weight),
        _pointer(stage_library.product_weights),
        species_pointer,
        _pointer(input_adjoint),
    )

    scale = float(np.abs(input_adjoint).max())
    for index in range(input_values.size):
        plus = input_values.copy()
        minus = input_values.copy()
        plus[index] += np.float32(EPS)
        minus[index] -= np.float32(EPS)
        finite_difference = (forward(plus) - forward(minus)) / (2.0 * EPS)
        residual = _relative_residual(
            float(input_adjoint[index]), finite_difference, scale
        )
        assert residual <= RELATIVE_BAND, (
            f"product stage reverse is not the gradient of its forward "
            f"wrt input {index}: {input_adjoint[index]} vs {finite_difference}"
        )


# --------------------------------------------------------------------------
# 5E-1A FP64 FD coverage for every h-stage linear and its adjoint.
#
# The original two tests above cover one linear and the product seam. This
# block drives each emitted FP64 host linear helper (linear_up, linear_res,
# linear_1, linear_2 — the M2.2 survivors; skip and product_linear no longer
# exist) against an independent NumPy
# contraction built from the projected blocks, including a multi-path l>0
# linear (linear_1) and the structural output masks resolved at prepare. The
# helpers are called with one node row; the layout is irrelevant to the
# adjoint identity, so this isolates the arithmetic while the descriptor
# contract tests pin the slabs.
# --------------------------------------------------------------------------

FD64_EPS = 1.0e-6
FD64_BAND = 2.0e-6


def _fd_linear_descriptor(contract, name):
    layer = contract["node_program"]["layers"][1]
    return layer["linears"][name]


def _fd_parameter_arrays(descriptor, rng):
    segments = {
        segment["name"]: (int(segment["offset"]), int(segment["count"]))
        for segment in descriptor["runtime_parameters"]["segments"]
    }
    parameters = np.zeros(
        int(descriptor["runtime_parameters"]["parameter_count"]), dtype=np.float64
    )
    weights = []
    for instruction in descriptor["instructions"]:
        input_block = descriptor["blocks"]["input"][int(instruction["input_block"])]
        output_block = descriptor["blocks"]["output"][int(instruction["output_block"])]
        inputs = int(input_block["multiplicity"])
        outputs = int(output_block["multiplicity"])
        weight = rng.uniform(-0.5, 0.5, size=(inputs, outputs)).astype(np.float64)
        weights.append(weight)
        offset = segments["weight"][0] + int(instruction["weight_offset"])
        parameters[offset : offset + inputs * outputs] = weight.reshape(-1)
    bias_offset, bias_count = segments["bias"]
    bias = None
    if bias_count:
        bias = rng.uniform(-0.5, 0.5, size=bias_count).astype(np.float64)
        parameters[bias_offset : bias_offset + bias_count] = bias
    # Output masks are resolved at prepare: a block an instruction writes has
    # every mask element exactly 1, an unwritten block emits nothing, so the
    # oracle uses that structural mask (the kernel no longer reads the segment).
    mask_offset, mask_count = segments["output_mask"]
    mask = np.zeros(mask_count, dtype=np.float64)
    output_blocks = descriptor["blocks"]["output"]
    for instruction in descriptor["instructions"]:
        block_index = int(instruction["output_block"])
        block = output_blocks[block_index]
        base = _fd_packed_base(output_blocks, block_index)
        extent = int(block["multiplicity"]) * int(block["components"])
        mask[base : base + extent] = 1.0
    parameters[mask_offset : mask_offset + mask_count] = mask
    return parameters, weights, bias, mask


def _fd_packed_base(blocks, block_index):
    return sum(
        int(block["multiplicity"]) * int(block["components"])
        for block in blocks[:block_index]
    )


def _fd_levels(blocks):
    levels = []
    prefix = 0
    for block in blocks:
        l = int(block["l"])
        assert int(block["components"]) == 2 * l + 1
        if not levels or levels[-1]["l"] != l:
            levels.append({"l": l, "q": 2 * l + 1, "W": 0, "prefix": prefix})
        levels[-1]["W"] += int(block["multiplicity"])
        prefix += (2 * l + 1) * int(block["multiplicity"])
    return levels


def _fd_block_within(levels, blocks, block):
    """The block's level and channel base inside that level's row.

    Node-major order is block-major while an l-major row is channel-major
    across the level's blocks, so the base is the sum of the multiplicities
    of the preceding same-l blocks — never `block['offset'] % W`.
    """
    for level in levels:
        within = 0
        for candidate in blocks:
            if int(candidate["l"]) != level["l"]:
                continue
            if candidate is block:
                return level, within
            within += int(candidate["multiplicity"])
    raise AssertionError((block, levels))


def _fd_index(levels, blocks, block, component, column):
    level, within = _fd_block_within(levels, blocks, block)
    return level["prefix"] + component * level["W"] + within + column


def _fd_forward(descriptor, parameters, weights, bias, mask, input_values):
    output = np.zeros(int(descriptor["dimensions"]["output"]), dtype=np.float64)
    for path_index, instruction in enumerate(descriptor["instructions"]):
        input_block = descriptor["blocks"]["input"][int(instruction["input_block"])]
        output_block = descriptor["blocks"]["output"][int(instruction["output_block"])]
        inputs = int(input_block["multiplicity"])
        outputs = int(output_block["multiplicity"])
        components = int(input_block["components"])
        input_levels = _fd_levels(descriptor["blocks"]["input"])
        output_levels = _fd_levels(descriptor["blocks"]["output"])
        path_weight = float(instruction["path_weight"])
        for component in range(components):
            source_values = np.asarray(
                [
                    input_values[
                        _fd_index(
                            input_levels,
                            descriptor["blocks"]["input"],
                            input_block,
                            component,
                            s,
                        )
                    ]
                    for s in range(inputs)
                ],
                dtype=np.float64,
            )
            contraction = weights[path_index].T @ source_values
            for target in range(outputs):
                output[
                    _fd_index(
                        output_levels,
                        descriptor["blocks"]["output"],
                        output_block,
                        component,
                        target,
                    )
                ] += path_weight * contraction[target]
    output_levels = _fd_levels(descriptor["blocks"]["output"])
    for block_index, block in enumerate(descriptor["blocks"]["output"]):
        multiplicity = int(block["multiplicity"])
        components = int(block["components"])
        packed_base = _fd_packed_base(descriptor["blocks"]["output"], block_index)
        for component in range(components):
            for channel in range(multiplicity):
                index = _fd_index(
                    output_levels,
                    descriptor["blocks"]["output"],
                    block,
                    component,
                    channel,
                )
                parameter_index = packed_base + channel * components + component
                value = output[index]
                if bias is not None:
                    value += bias[parameter_index]
                output[index] = value * mask[parameter_index]
    return output


def _fd_reverse(descriptor, parameters, weights, mask, output_adjoint):
    adjoint = np.zeros(int(descriptor["dimensions"]["input"]), dtype=np.float64)
    for path_index, instruction in enumerate(descriptor["instructions"]):
        input_block = descriptor["blocks"]["input"][int(instruction["input_block"])]
        output_block = descriptor["blocks"]["output"][int(instruction["output_block"])]
        inputs = int(input_block["multiplicity"])
        outputs = int(output_block["multiplicity"])
        components = int(input_block["components"])
        path_weight = float(instruction["path_weight"])
        packed_base = _fd_packed_base(
            descriptor["blocks"]["output"], int(instruction["output_block"])
        )
        input_levels = _fd_levels(descriptor["blocks"]["input"])
        output_levels = _fd_levels(descriptor["blocks"]["output"])
        for component in range(components):
            for source in range(inputs):
                total = 0.0
                for target in range(outputs):
                    parameter_index = packed_base + target * components + component
                    total += (
                        path_weight
                        * weights[path_index][source, target]
                        * mask[parameter_index]
                        * output_adjoint[
                            _fd_index(
                                output_levels,
                                descriptor["blocks"]["output"],
                                output_block,
                                component,
                                target,
                            )
                        ]
                    )
                adjoint[
                    _fd_index(
                        input_levels,
                        descriptor["blocks"]["input"],
                        input_block,
                        component,
                        source,
                    )
                ] += total
    return adjoint


FD64_FORWARD_PROBE = r"""
extern "C" void {name}_forward(
    const double* input, const double* parameters, double* output)
{{
    mh1_node_program_{name}_forward_rows(input, 1, parameters, output);
}}
"""

FD64_FORWARD_SCALED_PROBE = r"""
extern "C" void {name}_forward_scaled(
    const double* input, const double* parameters, const double* density,
    const double* residual, double* output)
{{
    double linear[{output_dimension}];
    // Layer 1's surviving linear_1 helper is unscaled and overwrites its
    // output; the register-resident gate owns normalization. Add the retained
    // residual explicitly for this scale-one contraction oracle.
    mh1_node_program_linear_1_forward_rows(input, 1, parameters, linear);
    for (std::int32_t index = 0; index < {output_dimension}; ++index)
        output[index] = residual[index] + linear[index];
}}
"""

FD64_REVERSE_PROBE = r"""
extern "C" void {name}_reverse(
    const double* output_adjoint, const double* parameters, double* input_adjoint)
{{
    mh1_node_program_{name}_reverse_rows(
        output_adjoint, 1, parameters, input_adjoint);
}}
"""


@pytest.fixture(scope="module")
def fd64_linear_library(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the stage FD checks")
    base = mh1_definition._get_wrapped_function()()
    model = _with_native_tree_payload(mh1_node_definition._get_wrapped_function()(base))
    contract = make_execution_mh1_v4_contract(model)
    directory = tmp_path_factory.mktemp("mh1-stage-fd64-lmajor")

    def render(stage):
        return render_mh1_pipeline_stage(
            model,
            stage,
            variant=get_stage_spec(stage).variants[0],
            artifact_id=f"mh1-stage-fd64-{stage}",
            target="host",
            precision="float64",
        )

    forward_source = render("h1_forward")
    reverse_source = render("h1_reverse")
    probes_forward = ""
    probes_reverse = ""
    # M2.2 survivors: the skip and product_linear helpers were deleted by the
    # composed tables; every remaining linear keeps its FP64 FD proof.
    for name in ("linear_up", "linear_res", "linear_1", "linear_2"):
        descriptor = _fd_linear_descriptor(contract, name)
        arguments = {
            "name": name,
            "input_dimension": int(descriptor["dimensions"]["input"]),
            "output_dimension": int(descriptor["dimensions"]["output"]),
        }
        if name == "linear_1":
            probes_forward += FD64_FORWARD_SCALED_PROBE.format(**arguments)
        else:
            probes_forward += FD64_FORWARD_PROBE.format(**arguments)
        probes_reverse += FD64_REVERSE_PROBE.format(**arguments)
    libraries = {}
    for direction, stage_source, probes in (
        ("forward", forward_source, probes_forward),
        ("reverse", reverse_source, probes_reverse),
    ):
        library = directory / f"fd64-linears-{direction}.so"
        source = directory / f"fd64-linears-{direction}.cpp"
        source.write_text(stage_source + probes, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O1",
                "-shared",
                "-fPIC",
                "-I",
                str(ABI_DIRECTORY),
                str(source),
                "-o",
                str(library),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        libraries[direction] = ctypes.CDLL(str(library))
    return SimpleNamespace(contract=contract, libraries=libraries)


@pytest.mark.parametrize(
    "name",
    ["linear_up", "linear_res", "linear_1", "linear_2"],
)
def test_h64_every_linear_forward_reverse_fd(fd64_linear_library, name):
    contract = fd64_linear_library.contract
    forward_library = fd64_linear_library.libraries["forward"]
    reverse_library = fd64_linear_library.libraries["reverse"]
    descriptor = _fd_linear_descriptor(contract, name)
    input_dimension = int(descriptor["dimensions"]["input"])
    output_dimension = int(descriptor["dimensions"]["output"])
    rng = np.random.default_rng(20261125 + len(name))
    parameters, weights, bias, mask = _fd_parameter_arrays(descriptor, rng)
    input_values = rng.uniform(-0.7, 0.7, size=input_dimension).astype(np.float64)
    residual = rng.uniform(-0.7, 0.7, size=output_dimension).astype(np.float64)
    density = np.asarray([1.0], dtype=np.float64)
    scaled = name == "linear_1"
    output_values = np.zeros(output_dimension, dtype=np.float64)
    forward = getattr(
        forward_library,
        f"{name}_forward_scaled" if scaled else f"{name}_forward",
    )
    forward.restype = None
    if scaled:
        forward.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        forward(
            _pointer64(input_values),
            _pointer64(parameters),
            _pointer64(density),
            _pointer64(residual),
            _pointer64(output_values),
        )
    else:
        forward.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        forward(
            _pointer64(input_values), _pointer64(parameters), _pointer64(output_values)
        )

    # The emitted forward must equal the independent contraction first; the
    # FD check below then proves the reverse is that forward's gradient.
    if scaled:
        expected = _fd_add_scaled_oracle(
            descriptor,
            parameters,
            weights,
            bias,
            mask,
            input_values,
            residual,
            1.0,
        )
    else:
        expected = _fd_forward(
            descriptor, parameters, weights, bias, mask, input_values
        )
    np.testing.assert_allclose(
        output_values,
        expected,
        rtol=1e-12,
        atol=1e-12,
        err_msg=f"{name} forward disagrees with the independent contraction",
    )

    def objective(values):
        if scaled:
            out = np.empty(output_dimension, dtype=np.float64)
            forward(
                _pointer64(values),
                _pointer64(parameters),
                _pointer64(density),
                _pointer64(residual),
                _pointer64(out),
            )
        else:
            out = np.zeros(output_dimension, dtype=np.float64)
            forward(_pointer64(values), _pointer64(parameters), _pointer64(out))
        return float(np.dot(out, residual))

    probe = residual / max(1.0, np.abs(residual).max())
    adjoint = np.zeros(input_dimension, dtype=np.float64)
    reverse = getattr(reverse_library, f"{name}_reverse")
    reverse.restype = None
    reverse.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    reverse(_pointer64(probe), _pointer64(parameters), _pointer64(adjoint))
    scale_value = float(np.abs(adjoint).max())
    for index in range(input_dimension):
        plus = input_values.copy()
        minus = input_values.copy()
        plus[index] += FD64_EPS
        minus[index] -= FD64_EPS
        finite_difference = (objective(plus) - objective(minus)) / (2.0 * FD64_EPS)
        residual_value = abs(adjoint[index] - finite_difference) / max(1.0, scale_value)
        assert residual_value <= FD64_BAND, (
            f"{name} reverse is not the FP64 gradient wrt input {index}: "
            f"{adjoint[index]} vs {finite_difference}"
        )


def _pointer64(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _fd_add_scaled_oracle(
    descriptor, parameters, weights, bias, mask, input_values, residual, scale
):
    output = residual.astype(np.float64).copy()
    output_levels = _fd_levels(descriptor["blocks"]["output"])
    for block_index, block in enumerate(descriptor["blocks"]["output"]):
        multiplicity = int(block["multiplicity"])
        components = int(block["components"])
        packed_base = _fd_packed_base(descriptor["blocks"]["output"], block_index)
        if bias is None:
            continue
        for component in range(components):
            for channel in range(multiplicity):
                index = _fd_index(
                    output_levels,
                    descriptor["blocks"]["output"],
                    block,
                    component,
                    channel,
                )
                parameter_index = packed_base + channel * components + component
                output[index] += scale * bias[parameter_index] * mask[parameter_index]
    for path_index, instruction in enumerate(descriptor["instructions"]):
        input_block = descriptor["blocks"]["input"][int(instruction["input_block"])]
        output_block = descriptor["blocks"]["output"][int(instruction["output_block"])]
        inputs = int(input_block["multiplicity"])
        outputs = int(output_block["multiplicity"])
        components = int(input_block["components"])
        input_levels = _fd_levels(descriptor["blocks"]["input"])
        path_weight = float(instruction["path_weight"])
        packed_base = _fd_packed_base(
            descriptor["blocks"]["output"], int(instruction["output_block"])
        )
        for component in range(components):
            source_values = np.asarray(
                [
                    input_values[
                        _fd_index(
                            input_levels,
                            descriptor["blocks"]["input"],
                            input_block,
                            component,
                            s,
                        )
                    ]
                    for s in range(inputs)
                ],
                dtype=np.float64,
            )
            contraction = weights[path_index].T @ source_values
            for target in range(outputs):
                parameter_index = packed_base + target * components + component
                index = _fd_index(
                    output_levels,
                    descriptor["blocks"]["output"],
                    output_block,
                    component,
                    target,
                )
                output[index] += (
                    scale * path_weight * contraction[target] * mask[parameter_index]
                )
    return output


def test_fd_index_uses_block_aware_within_for_same_l_blocks():
    """Same-l blocks at offsets 8/20/32 (W=12) own within 0/4/8.

    The old offset-decomposition read block 1's offset 20 as row 1, within 0
    and collided every same-l block into the level's first channels. The
    expected indices and the nonunit-path output below are hand-derived, not
    produced by the helper under test.
    """
    blocks = [
        {"offset": 0, "multiplicity": 8, "components": 1, "l": 0, "parity": "e"},
        {"offset": 8, "multiplicity": 4, "components": 3, "l": 1, "parity": "o"},
        {"offset": 20, "multiplicity": 4, "components": 3, "l": 1, "parity": "e"},
        {"offset": 32, "multiplicity": 4, "components": 3, "l": 1, "parity": "o"},
    ]
    levels = _fd_levels(blocks)
    assert [(level["q"], level["W"]) for level in levels] == [(1, 8), (3, 12)]
    # prefix 8 + component 2 * W 12 + within {0,4,8} + column 3.
    assert _fd_index(levels, blocks, blocks[1], 2, 3) == 35
    assert _fd_index(levels, blocks, blocks[2], 2, 3) == 39
    assert _fd_index(levels, blocks, blocks[3], 2, 3) == 43

    # A nonunit path from block 2 (input within 4) into block 3 (output within
    # 8): input (component 1, source 2) sits at index 8+12+4+2 = 26 and output
    # (component 1, target 3) at 8+12+8+3 = 31.
    descriptor = {
        "dimensions": {"input": 44, "output": 44},
        "blocks": {"input": blocks, "output": blocks},
        "instructions": [{"input_block": 2, "output_block": 3, "path_weight": 0.75}],
    }
    weights = [np.zeros((4, 4), dtype=np.float64)]
    weights[0][2, 3] = 5.0
    mask = np.full(44, 2.0, dtype=np.float64)
    input_values = np.zeros(44, dtype=np.float64)
    input_values[26] = 2.0
    output = _fd_add_scaled_oracle(
        descriptor,
        np.zeros(0, dtype=np.float64),
        weights,
        None,
        mask,
        input_values,
        np.zeros(44, dtype=np.float64),
        2.0,
    )
    assert output[31] == 30.0  # 2.0 * 0.75 * (5.0 * 2.0) * 2.0
    assert np.count_nonzero(output) == 1
