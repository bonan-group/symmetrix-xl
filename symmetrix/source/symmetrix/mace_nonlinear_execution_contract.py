"""Canonical generation contracts for MACE-MH-1 UVU kernels.

The contract deliberately contains no learned tensor values.  It identifies the
generated program shared by checkpoints with the same architecture while the
learned affine weights remain runtime inputs loaded from the model JSON.

Polar family contracts build on these neutral backbone descriptors in the
family-owned :mod:`symmetrix.mace_polar_execution_contract` module.
"""

from __future__ import annotations

import hashlib
import math
import re
from copy import deepcopy
from typing import Any, Mapping

from .mace_execution_contract import (
    canonical_json,
    make_generated_m1_contract,
    make_standard_m0_contract,
)

MH1_SCHEMA = "symmetrix.execution.mh1_uvu"
MH1_SCHEMA_VERSION = 3
MH1_CONTRACT_TAG = f"{MH1_SCHEMA}/{MH1_SCHEMA_VERSION}"
MH1_CONTRACT_KEY = "MH1_UVU"
MH1_V4_SCHEMA_VERSION = 4
MH1_V4_CONTRACT_TAG = f"{MH1_SCHEMA}/{MH1_V4_SCHEMA_VERSION}"
MH1_NODE_PROGRAM_TAG = "symmetrix.execution.mh1.node-program/1"
MH1_NODE_RUNTIME_LAYOUT_TAG = "symmetrix.execution.mh1.node-runtime-layout/2"

_MH1_LEGACY_SCHEMA_VERSION = 1
_MH1_LEGACY_CONTRACT_TAG = f"{MH1_SCHEMA}/{_MH1_LEGACY_SCHEMA_VERSION}"
_MH1_V2_SCHEMA_VERSION = 2
_MH1_V2_CONTRACT_TAG = f"{MH1_SCHEMA}/{_MH1_V2_SCHEMA_VERSION}"
_MH1_V3_SCHEMA_VERSION = 3
_MH1_V3_CONTRACT_TAG = f"{MH1_SCHEMA}/{_MH1_V3_SCHEMA_VERSION}"

#: The model types whose backbone JSON carries the contracts this module builds.
#: The MH-1 family's own models are the original domain; the PolarMACE family's
#: models are the same MH-1 backbone plus the polar deltas, and they embed both
#: identities -- the backbone's ``MH1_UVU`` and their own ``POLAR_BACKBONE``.
#: Neither identity's fingerprints fold the model type (the descriptors are
#: read from the backbone's own data), so the same backbone under either stamp
#: is the same contract.
BACKBONE_MODEL_TYPES = ("MACE_Nonlinear", "MACE_Polar")

_INTERACTION_CLASS = "RealAgnosticResidualNonLinearInteractionBlock"
_IRREP = re.compile(r"(?P<multiplicity>[0-9]+)x(?P<l>[0-9]+)(?P<parity>[eo])")
_LAYOUTS_V2 = {
    "source_values": "node,input_1_component",
    "edge_prefix": "edge,prefix_component",
    "edge_harmonics": "edge,input_2_component",
    "messages": "receiver,output_component",
    "source_adjoint": "source,input_1_component",
    "edge_prefix_adjoint": "edge,prefix_component",
    "edge_harmonics_adjoint": "edge,input_2_component",
}
_LAYOUTS = {
    "source_values": {
        "axes": ["node", "input_1_component"],
        "feature_layout": "ir_mul",
    },
    "edge_prefix": {
        "axes": ["edge", "prefix_component"],
        "feature_layout": "dense",
    },
    "edge_harmonics": {
        "axes": ["edge", "input_2_component"],
        "feature_layout": "ir_mul",
    },
    "messages": {
        "axes": ["receiver", "output_component"],
        "feature_layout": "ir_mul",
    },
    "source_adjoint": {
        "axes": ["source", "input_1_component"],
        "feature_layout": "ir_mul",
    },
    "edge_prefix_adjoint": {
        "axes": ["edge", "prefix_component"],
        "feature_layout": "dense",
    },
    "edge_harmonics_adjoint": {
        "axes": ["edge", "input_2_component"],
        "feature_layout": "ir_mul",
    },
    "runtime_node_feature_layout": "mul_ir",
    "generated_node_feature_layout": "ir_mul",
}
_DERIVATIVES = {
    "forward": True,
    "state_adjoint": True,
    "source_adjoint": True,
    "coordinate": {
        "radial": True,
        "harmonics": True,
        "cutoff": True,
    },
    "parameter_gradients": False,
    "double_backward": False,
}


def node_execution_schedule(layer_count: int) -> dict[str, Any]:
    """Return the staged node-execution schedule for ``layer_count`` layers.

    The forward schedule gives every interaction layer a node-program phase
    before its edge tensor product and one after it, and the last layer's
    finish phase closes the schedule; the reverse schedule mirrors it from the
    last layer back to the first.  The phase names are the contract's own
    vocabulary, so the schedule a native orchestration reads names the same
    stages the generated descriptor stores, and a topology with a different
    layer count is described by the same builder instead of a fixed literal.
    """

    if (
        isinstance(layer_count, bool)
        or not isinstance(layer_count, int)
        or layer_count < 1
    ):
        raise ValueError("MH1 node execution requires at least one layer")
    forward_phases = ["prepare_layer_0"]
    for layer in range(1, layer_count):
        forward_phases.append(f"finish_layer_{layer - 1}_prepare_layer_{layer}")
    forward_phases.append(f"finish_layer_{layer_count - 1}")
    forward_schedule: list[dict[str, Any]] = []
    for layer in range(layer_count):
        forward_schedule.append(
            {"kind": "node_program", "phase": forward_phases[layer]}
        )
        forward_schedule.append({"kind": "edge_tensor_product", "layer": layer})
    forward_schedule.append(
        {"kind": "node_program", "phase": forward_phases[layer_count]}
    )

    reverse_phases = [f"reverse_layer_{layer_count - 1}"]
    for layer in range(layer_count - 2, -1, -1):
        reverse_phases.append(f"propagate_layer_{layer + 1}_reverse_layer_{layer}")
    reverse_schedule: list[dict[str, Any]] = []
    for position in range(layer_count):
        reverse_schedule.append(
            {"kind": "node_program", "phase": reverse_phases[position]}
        )
        reverse_schedule.append(
            {
                "kind": "edge_tensor_product_reverse",
                "layer": layer_count - 1 - position,
            }
        )
    return {
        "forward_phases": forward_phases,
        "forward_schedule": forward_schedule,
        "reverse_phases": reverse_phases,
        "reverse_schedule": reverse_schedule,
        "tensor_product_is_a_global_dependency_boundary": True,
    }


#: The two-layer schedule the staged contract was first authored with.  It is
#: the ``node_execution_schedule(2)`` value, kept as a named constant so the
#: projection helpers and the compatibility tests can state the admitted
#: identity without rebuilding it.
_NODE_EXECUTION = node_execution_schedule(2)

_NODE_DERIVATIVES = {
    "state_adjoint": True,
    "message_adjoint": True,
    "density_adjoint": True,
    "parameter_gradients": False,
    "type_gradients": False,
    "double_backward": False,
}
_LINEAR_RUNTIME_PARAMETER_ORDER = [
    "instruction_weights_row_major",
    "bias",
    "output_mask_ir_mul",
]
_PRODUCT_COEFFICIENT_ORDER = [
    "block",
    "output_component",
    "degree_then_lexicographic_term",
    "element",
    "channel",
]


def _fingerprint(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_shape(value: Any, name: str, rank: int) -> list[int]:
    if not isinstance(value, list) or len(value) != rank:
        raise ValueError(f"{name} must be a rank-{rank} tensor shape")
    return [_require_int(item, name, 0) for item in value]


def _irrep_blocks(signature: Any, name: str) -> tuple[str, list[dict[str, int | str]]]:
    if not isinstance(signature, str):
        raise ValueError(f"{name} must be an irrep signature")
    compact = signature.replace(" ", "")
    parts = compact.split("+") if compact else []
    blocks = []
    offset = 0
    for index, part in enumerate(parts):
        match = _IRREP.fullmatch(part)
        if match is None:
            raise ValueError(f"{name} contains an unsupported irrep block")
        multiplicity = int(match.group("multiplicity"))
        l_value = int(match.group("l"))
        if multiplicity <= 0:
            raise ValueError(f"{name} multiplicities must be positive")
        components = 2 * l_value + 1
        blocks.append(
            {
                "index": index,
                "multiplicity": multiplicity,
                "l": l_value,
                "parity": match.group("parity"),
                "components": components,
                "offset": offset,
            }
        )
        offset += multiplicity * components
    if not blocks:
        raise ValueError(f"{name} must not be empty")
    canonical = "+".join(
        f"{block['multiplicity']}x{block['l']}{block['parity']}" for block in blocks
    )
    return canonical, blocks


def _tensor_shape(definition: Mapping[str, Any], name: str, rank: int) -> list[int]:
    tensor = definition.get(name)
    if not isinstance(tensor, Mapping):
        raise ValueError(f"{name} must be a serialized tensor")
    return _require_shape(tensor.get("shape"), f"{name}.shape", rank)


def _tensor_values(
    definition: Mapping[str, Any], name: str, rank: int
) -> tuple[list[int], list[Any]]:
    shape = _tensor_shape(definition, name, rank)
    tensor = definition[name]
    values = tensor.get("values")
    if not isinstance(values, list) or len(values) != math.prod(shape):
        raise ValueError(f"{name}.values are inconsistent with its shape")
    return shape, values


def _linear_output_dimension(definition: Any, name: str) -> int:
    if not isinstance(definition, Mapping):
        raise ValueError(f"{name} must be a serialized e3nn linear")
    _, blocks = _irrep_blocks(definition.get("irreps_out"), f"{name}.irreps_out")
    return sum(
        int(block["multiplicity"]) * int(block["components"]) for block in blocks
    )


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _irrep_dimension(blocks: list[dict[str, int | str]]) -> int:
    return sum(
        int(block["multiplicity"]) * int(block["components"]) for block in blocks
    )


def _block_identity(block: Mapping[str, Any]) -> tuple[int, int, str]:
    return (
        int(block["multiplicity"]),
        int(block["l"]),
        str(block["parity"]),
    )


def _linear_descriptor(definition: Any, name: str) -> dict[str, Any]:
    """Describe an e3nn linear while keeping all tensor values runtime-only."""

    if not isinstance(definition, Mapping):
        raise ValueError(f"{name} must be a serialized e3nn linear")
    irreps_in, input_blocks = _irrep_blocks(
        definition.get("irreps_in"), f"{name}.irreps_in"
    )
    irreps_out, output_blocks = _irrep_blocks(
        definition.get("irreps_out"), f"{name}.irreps_out"
    )
    input_dimension = _irrep_dimension(input_blocks)
    output_dimension = _irrep_dimension(output_blocks)
    instructions = definition.get("instructions")
    if not isinstance(instructions, list):
        raise ValueError(f"{name}.instructions must be a list")

    paths = []
    weight_count = 0
    for index, instruction in enumerate(instructions):
        if not isinstance(instruction, Mapping):
            raise ValueError(f"{name}.instructions[{index}] must be an object")
        input_index = _require_int(
            instruction.get("i_in"), f"{name}.instructions[{index}].i_in"
        )
        output_index = _require_int(
            instruction.get("i_out"), f"{name}.instructions[{index}].i_out"
        )
        if input_index >= len(input_blocks) or output_index >= len(output_blocks):
            raise ValueError(f"{name}.instructions[{index}] irrep index is invalid")
        input_block = input_blocks[input_index]
        output_block = output_blocks[output_index]
        if (
            input_block["l"] != output_block["l"]
            or input_block["parity"] != output_block["parity"]
        ):
            raise ValueError(f"{name}.instructions[{index}] is not equivariant")
        path_shape = _require_shape(
            instruction.get("path_shape"),
            f"{name}.instructions[{index}].path_shape",
            2,
        )
        expected_shape = [
            int(input_block["multiplicity"]),
            int(output_block["multiplicity"]),
        ]
        if path_shape != expected_shape:
            raise ValueError(f"{name}.instructions[{index}] path shape is inconsistent")
        if instruction.get("has_weight", True) is not True:
            raise ValueError(f"{name}.instructions[{index}] must have a weight")
        path_weight = _require_finite_number(
            instruction.get("path_weight", 1.0),
            f"{name}.instructions[{index}].path_weight",
        )
        count = math.prod(path_shape)
        paths.append(
            {
                "index": index,
                "input_block": input_index,
                "output_block": output_index,
                "l": int(input_block["l"]),
                "parity": input_block["parity"],
                "path_shape": path_shape,
                "path_weight": path_weight,
                "weight_offset": weight_count,
                "weight_count": count,
            }
        )
        weight_count += count
    weight_shape, _ = _tensor_values(definition, "weight", 1)
    bias_shape, _ = _tensor_values(definition, "bias", 1)
    output_mask_shape, _ = _tensor_values(definition, "output_mask", 1)
    if weight_shape != [weight_count]:
        raise ValueError(f"{name}.weight shape is inconsistent")
    # e3nn biased linears carry one bias entry per scalar output channel;
    # unbiased linears serialize an empty vector.
    scalar_output_dimension = sum(
        int(block["multiplicity"]) for block in output_blocks if int(block["l"]) == 0
    )
    if bias_shape not in ([0], [scalar_output_dimension]):
        raise ValueError(f"{name}.bias shape is inconsistent")
    if output_mask_shape != [output_dimension]:
        raise ValueError(f"{name}.output_mask shape is inconsistent")

    bias_count = bias_shape[0]
    output_mask_count = output_mask_shape[0]
    return {
        "irreps": {"input": irreps_in, "output": irreps_out},
        "blocks": {
            "input": deepcopy(input_blocks),
            "output": deepcopy(output_blocks),
        },
        "dimensions": {
            "input": input_dimension,
            "output": output_dimension,
        },
        "instructions": paths,
        "runtime_parameters": {
            "scalar_type": "runtime_precision",
            "order": deepcopy(_LINEAR_RUNTIME_PARAMETER_ORDER),
            "segments": [
                {"name": "weight", "offset": 0, "count": weight_count},
                {
                    "name": "bias",
                    "offset": weight_count,
                    "count": bias_count,
                },
                {
                    "name": "output_mask",
                    "offset": weight_count + bias_count,
                    "count": output_mask_count,
                },
            ],
            "parameter_count": weight_count + bias_count + output_mask_count,
        },
    }


def _linear_value(item: Any, name: str) -> float:
    """A mask or bias value; non-finite values are resolved by the caller."""

    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise ValueError(f"{name} must be numeric")
    return float(item)


def linear_output_written(definition: Any, name: str) -> list[bool]:
    """Resolve each e3nn linear output block's mask at generation time.

    One boolean per output block: ``True`` when an instruction writes the
    block, whose every mask element must then be exactly ``1.0`` (generated
    code applies no mask); ``False`` when nothing writes it, whose
    ``bias * mask`` output must be exactly zero so no work is emitted. Any
    other shape is refused, naming the linear, block, and offending value
    (steering F: resolve, do not interpret).
    """

    if not isinstance(definition, Mapping):
        raise ValueError(f"{name} must be a serialized e3nn linear")
    _, blocks = _irrep_blocks(definition.get("irreps_out"), f"{name}.irreps_out")
    instructions = definition.get("instructions")
    if not isinstance(instructions, list):
        raise ValueError(f"{name}.instructions must be a list")
    mask_shape, mask_values = _tensor_values(definition, "output_mask", 1)
    output_dimension = _irrep_dimension(blocks)
    if mask_shape != [output_dimension]:
        raise ValueError(f"{name}.output_mask shape is inconsistent")
    bias_shape, bias_values = _tensor_values(definition, "bias", 1)
    scalar_outputs = sum(
        int(block["multiplicity"]) for block in blocks if int(block["l"]) == 0
    )
    if bias_shape not in ([0], [scalar_outputs]):
        raise ValueError(f"{name}.bias shape is inconsistent")
    written = [False] * len(blocks)
    for index, instruction in enumerate(instructions):
        if not isinstance(instruction, Mapping):
            raise ValueError(f"{name}.instructions[{index}] must be an object")
        output_index = instruction.get("i_out")
        if (
            isinstance(output_index, bool)
            or not isinstance(output_index, int)
            or not 0 <= output_index < len(blocks)
        ):
            raise ValueError(f"{name}.instructions[{index}].i_out is invalid")
        written[output_index] = True
    resolution = []
    for index, block in enumerate(blocks):
        offset = int(block["offset"])
        multiplicity = int(block["multiplicity"])
        extent = multiplicity * int(block["components"])
        for element in range(extent):
            position = offset + element
            mask_value = _linear_value(
                mask_values[position], f"{name}.output_mask[{position}]"
            )
            if written[index]:
                if mask_value != 1.0:
                    raise ValueError(
                        f"{name}.output_mask block {index} element {position} is "
                        f"{mask_value!r}, but an instruction writes that block "
                        "and generated code applies no mask"
                    )
                continue
            bias_value = 0.0
            if int(block["l"]) == 0 and bias_shape[0]:
                bias_value = _linear_value(
                    bias_values[position], f"{name}.bias[{position}]"
                )
            value = bias_value * mask_value
            if not value == 0.0:
                raise ValueError(
                    f"{name}.output_mask block {index} element {position} leaves "
                    f"an unwritten output at {value!r} (bias {bias_value!r}, "
                    f"mask {mask_value!r})"
                )
        resolution.append(written[index])
    return resolution


def _linear_structure_payload(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "input_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["input"]
        ],
        "output_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["output"]
        ],
        "paths": [
            {
                "input_block": path["input_block"],
                "output_block": path["output_block"],
                "l": path["l"],
                "parity": path["parity"],
            }
            for path in descriptor["instructions"]
        ],
        "has_bias": descriptor["runtime_parameters"]["segments"][1]["count"] > 0,
    }


def _activation_constants(value: Any, name: str) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [
        _require_finite_number(item, f"{name}[{index}]")
        for index, item in enumerate(value)
    ]


def _gate_descriptor(definition: Any, name: str) -> dict[str, Any]:
    if not isinstance(definition, Mapping):
        raise ValueError(f"{name} must be a serialized gate")
    parsed = {}
    blocks = {}
    for key in (
        "irreps_in",
        "irreps_out",
        "irreps_scalars",
        "irreps_gates",
        "irreps_gated",
    ):
        parsed[key], blocks[key] = _irrep_blocks(definition.get(key), f"{name}.{key}")
    if definition.get("scalar_activation") != "silu":
        raise ValueError(f"{name}.scalar_activation must be 'silu'")
    if definition.get("gate_activation") != "sigmoid":
        raise ValueError(f"{name}.gate_activation must be 'sigmoid'")
    scalar_constants = _activation_constants(
        definition.get("scalar_activation_constants"),
        f"{name}.scalar_activation_constants",
    )
    gate_constants = _activation_constants(
        definition.get("gate_activation_constants"),
        f"{name}.gate_activation_constants",
    )
    if len(scalar_constants) != len(blocks["irreps_scalars"]):
        raise ValueError(f"{name} scalar activation count is inconsistent")
    if len(gate_constants) != len(blocks["irreps_gated"]):
        raise ValueError(f"{name} gate activation count is inconsistent")
    if any(
        int(block["l"]) != 0 or block["parity"] != "e"
        for block in blocks["irreps_scalars"] + blocks["irreps_gates"]
    ):
        raise ValueError(f"{name} scalars and gates must be even scalars")

    dimensions = {key: _irrep_dimension(value) for key, value in blocks.items()}
    planned_gate_count = sum(
        int(block["multiplicity"]) for block in blocks["irreps_gated"]
    )
    if (
        dimensions["irreps_in"]
        != dimensions["irreps_scalars"]
        + dimensions["irreps_gates"]
        + dimensions["irreps_gated"]
        or dimensions["irreps_out"]
        != dimensions["irreps_scalars"] + dimensions["irreps_gated"]
        or dimensions["irreps_gates"] != planned_gate_count
    ):
        raise ValueError(f"{name} irrep dimensions are inconsistent")
    expected_output = [
        _block_identity(block)
        for block in blocks["irreps_scalars"] + blocks["irreps_gated"]
    ]
    if [_block_identity(block) for block in blocks["irreps_out"]] != expected_output:
        raise ValueError(f"{name}.irreps_out is inconsistent")

    gate_offset = dimensions["irreps_scalars"]
    gated_offset = gate_offset + dimensions["irreps_gates"]
    output_offset = dimensions["irreps_scalars"]
    pairing = []
    for index, block in enumerate(blocks["irreps_gated"]):
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        pairing.append(
            {
                "gated_block": index,
                "multiplicity": multiplicity,
                "l": int(block["l"]),
                "parity": block["parity"],
                "gate_offset": gate_offset,
                "gated_offset": gated_offset,
                "output_offset": output_offset,
                "component_width": width,
            }
        )
        gate_offset += multiplicity
        gated_offset += multiplicity * width
        output_offset += multiplicity * width

    return {
        "irreps": parsed,
        "blocks": {key: deepcopy(value) for key, value in blocks.items()},
        "dimensions": dimensions,
        "scalar_activation": {
            "name": "silu",
            "constants": scalar_constants,
        },
        "gate_activation": {
            "name": "sigmoid",
            "constants": gate_constants,
        },
        "pairing": pairing,
    }


def _gate_structure_payload(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scalar_activation": descriptor["scalar_activation"]["name"],
        "gate_activation": descriptor["gate_activation"]["name"],
        "scalar_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["irreps_scalars"]
        ],
        "gated_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["irreps_gated"]
        ],
    }


def _require_retained_product_output_blocks(
    index: int, output_blocks: list[dict[str, int | str]], channels: int
) -> None:
    """Retained backbone taps keep full hidden irreps on every target."""

    for block_index, block in enumerate(output_blocks):
        if (
            int(block["multiplicity"]) != channels
            or int(block["l"]) != block_index
            or block["parity"] != ("e" if block_index % 2 == 0 else "o")
        ):
            raise ValueError(
                f"products[{index}] output irreps are outside the retained "
                "keep-last-layer support matrix"
            )


def _product_descriptor(
    index: int,
    definition: Any,
    *,
    last: bool,
    keep_last_layer_irreps: bool = False,
) -> dict[str, Any]:
    if not isinstance(definition, Mapping):
        raise ValueError(f"products[{index}] must be an object")
    if definition.get("use_sc") is not True:
        raise ValueError(f"products[{index}] must use a skip connection")
    if definition.get("use_agnostic_product") is not True:
        raise ValueError(f"products[{index}] must use an agnostic product")
    symmetric = definition.get("symmetric_contractions")
    if not isinstance(symmetric, Mapping):
        raise ValueError(f"products[{index}].symmetric_contractions must be an object")

    irreps_in, input_blocks = _irrep_blocks(
        symmetric.get("irreps_in"),
        f"products[{index}].symmetric_contractions.irreps_in",
    )
    irreps_out, output_blocks = _irrep_blocks(
        symmetric.get("irreps_out"),
        f"products[{index}].symmetric_contractions.irreps_out",
    )
    channels = int(input_blocks[0]["multiplicity"])
    if len(input_blocks) not in (3, 4) or any(
        int(block["multiplicity"]) != channels
        or int(block["l"]) != block_index
        or block["parity"] != ("e" if block_index % 2 == 0 else "o")
        for block_index, block in enumerate(input_blocks)
    ):
        raise ValueError(
            f"products[{index}] input irreps are outside the MH-1 support matrix"
        )
    if keep_last_layer_irreps:
        _require_retained_product_output_blocks(index, output_blocks, channels)
    else:
        # Every layer but the last produces the node representation the next
        # layer consumes; the last layer produces the scalar representation its
        # readout consumes.  The rule is stated against the layer's position
        # rather than a fixed pair, so a topology with a different layer count
        # is described by the same support matrix.
        expected_output = (
            [(channels, 0, "e")] if last else [(channels, 0, "e"), (channels, 1, "o")]
        )
        if [_block_identity(block) for block in output_blocks] != expected_output:
            raise ValueError(
                f"products[{index}] output irreps are outside the MH-1 support matrix"
            )

    for field in ("node_feats_irreps", "target_irreps"):
        declared, _ = _irrep_blocks(definition.get(field), f"products[{index}].{field}")
        if declared != irreps_out:
            raise ValueError(f"products[{index}].{field} is inconsistent")
    linear = _linear_descriptor(definition.get("linear"), f"products[{index}].linear")
    if (
        linear["irreps"]["input"] != irreps_out
        or linear["irreps"]["output"] != irreps_out
    ):
        raise ValueError(f"products[{index}].linear irreps are inconsistent")

    contractions = symmetric.get("contractions")
    if not isinstance(contractions, list) or len(contractions) != len(output_blocks):
        raise ValueError(f"products[{index}] contraction outputs are inconsistent")
    angular_dimension = sum(int(block["components"]) for block in input_blocks)
    block_programs = []
    flat_terms = []
    components = []
    coefficient_offset = 0
    angular_offset = 0
    for block_index, (raw, output_block) in enumerate(zip(contractions, output_blocks)):
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"products[{index}].contractions[{block_index}] must be an object"
            )
        correlation = _require_int(
            raw.get("correlation"),
            f"products[{index}].contractions[{block_index}].correlation",
            1,
        )
        if correlation != 3:
            raise ValueError(
                f"products[{index}] requires correlation-three contractions"
            )
        weights = raw.get("weights")
        u_tensors = raw.get("u_tensors")
        if not isinstance(weights, list) or len(weights) != correlation - 1:
            raise ValueError(f"products[{index}] contraction weights are inconsistent")
        if not isinstance(u_tensors, list) or len(u_tensors) != correlation:
            raise ValueError(f"products[{index}] U tensors are inconsistent")

        width = int(output_block["components"])
        component_terms: list[set[tuple[int, tuple[int, ...]]]] = [
            set() for _ in range(width)
        ]
        degree_programs = []
        element_count: int | None = None
        for degree in range(1, correlation + 1):
            output_axes = 0 if int(output_block["l"]) == 0 else 1
            u_shape, u_values = _tensor_values(
                {"u": u_tensors[degree - 1]},
                "u",
                degree + output_axes + 1,
            )
            if output_axes and u_shape[0] != width:
                raise ValueError(f"products[{index}] U output shape is inconsistent")
            if any(
                u_shape[output_axes + axis] != angular_dimension
                for axis in range(degree)
            ):
                raise ValueError(f"products[{index}] U angular shape is inconsistent")
            parameters = u_shape[-1]
            if parameters <= 0:
                raise ValueError(
                    f"products[{index}] U parameter count must be positive"
                )
            selected_weights = (
                raw.get("weights_max")
                if degree == correlation
                else weights[correlation - degree - 1]
            )
            weight_shape, _ = _tensor_values(
                {"weights": selected_weights}, "weights", 3
            )
            if weight_shape[1:] != [parameters, channels]:
                raise ValueError(
                    f"products[{index}] contraction weight shape is inconsistent"
                )
            if weight_shape[0] != 1:
                raise ValueError(
                    f"products[{index}] agnostic products require one coefficient element"
                )
            if element_count is None:
                element_count = weight_shape[0]
            elif element_count != weight_shape[0]:
                raise ValueError(
                    f"products[{index}] element dimensions are inconsistent"
                )

            numeric_u = []
            for value_index, value in enumerate(u_values):
                numeric_u.append(
                    _require_finite_number(
                        value,
                        f"products[{index}].contractions[{block_index}]"
                        f".u_tensors[{degree - 1}].values[{value_index}]",
                    )
                )
            tuple_count = angular_dimension**degree
            for component in range(width):
                component_base = (
                    component * tuple_count * parameters if output_axes else 0
                )
                for tuple_index in range(tuple_count):
                    value_base = component_base + tuple_index * parameters
                    if not any(
                        numeric_u[value_base + parameter] != 0.0
                        for parameter in range(parameters)
                    ):
                        continue
                    remainder = tuple_index
                    angular_indices = [0] * degree
                    for axis in range(degree - 1, -1, -1):
                        angular_indices[axis] = remainder % angular_dimension
                        remainder //= angular_dimension
                    component_terms[component].add(
                        (degree, tuple(sorted(angular_indices)))
                    )
            degree_programs.append(
                {
                    "degree": degree,
                    "parameters": parameters,
                    "u_shape": u_shape,
                    "weight_shape": weight_shape,
                }
            )

        block_term_begin = len(flat_terms)
        for component, terms in enumerate(component_terms):
            term_begin = len(flat_terms)
            for degree, angular_indices in sorted(terms):
                flat_terms.append(
                    {
                        "index": len(flat_terms),
                        "output_block": block_index,
                        "block_component": component,
                        "degree": degree,
                        "angular_indices": list(angular_indices),
                    }
                )
            components.append(
                {
                    "output_block": block_index,
                    "block_component": component,
                    "output_component_offset": (
                        int(output_block["offset"]) + component * channels
                    ),
                    "output_channel_stride": 1,
                    "term_begin": term_begin,
                    "term_end": len(flat_terms),
                }
            )
        term_count = len(flat_terms) - block_term_begin
        coefficient_count = term_count * int(element_count) * channels
        block_programs.append(
            {
                "index": block_index,
                "l": int(output_block["l"]),
                "parity": output_block["parity"],
                "width": width,
                "angular_offset": angular_offset,
                "term_begin": block_term_begin,
                "term_end": len(flat_terms),
                "degree_programs": degree_programs,
                "runtime_coefficients": {
                    "element_count": int(element_count),
                    "channel_count": channels,
                    "offset": coefficient_offset,
                    "count": coefficient_count,
                    "order": deepcopy(_PRODUCT_COEFFICIENT_ORDER),
                    "source": "runtime_folded_u_times_contraction_weights",
                },
            }
        )
        coefficient_offset += coefficient_count
        angular_offset += width

    if not flat_terms:
        raise ValueError(f"products[{index}] compiled product topology is empty")
    angular_layout = []
    for block in input_blocks:
        for component in range(int(block["components"])):
            angular_layout.append(
                {
                    "angular_index": len(angular_layout),
                    "component_offset": (int(block["offset"]) + component * channels),
                    "channel_stride": 1,
                }
            )
    return {
        "index": index,
        "irreps": {"input": irreps_in, "output": irreps_out},
        "blocks": {
            "input": deepcopy(input_blocks),
            "output": deepcopy(output_blocks),
        },
        "dimensions": {
            "channels": channels,
            "angular": angular_dimension,
            "input": _irrep_dimension(input_blocks),
            "output": _irrep_dimension(output_blocks),
        },
        "correlation": 3,
        "use_sc": True,
        "use_agnostic_product": True,
        "feature_layout": "ir_mul",
        "angular_layout": angular_layout,
        "blocks_program": block_programs,
        "components": components,
        "terms": flat_terms,
        "runtime_coefficient_count": coefficient_offset,
        "linear": linear,
    }


def project_execution_mh1_product_contract(
    product: Mapping[str, Any], *, final: bool
) -> dict[str, Any]:
    """Project one validated MH-1 product onto the canonical contraction ABI.

    Only the raw symmetric contraction is projected.  The product's following
    linear, skip connection, and the rest of the MH-1 node program deliberately
    remain outside this contract.
    """

    if not isinstance(product, Mapping):
        raise ValueError("MH-1 product descriptor must be an object")
    if not isinstance(final, bool):
        raise ValueError("MH-1 product final marker must be boolean")
    if product.get("feature_layout") != "ir_mul":
        raise ValueError("MH-1 product feature layout is inconsistent")
    if product.get("use_sc") is not True:
        raise ValueError("MH-1 product descriptor must retain its skip connection")
    if product.get("use_agnostic_product") is not True:
        raise ValueError("MH-1 product descriptor must be element agnostic")

    dimensions = product.get("dimensions")
    blocks = product.get("blocks")
    if not isinstance(dimensions, Mapping) or not isinstance(blocks, Mapping):
        raise ValueError("MH-1 product dimensions and blocks are required")
    input_blocks = blocks.get("input")
    output_blocks = blocks.get("output")
    if not isinstance(input_blocks, list) or not isinstance(output_blocks, list):
        raise ValueError("MH-1 product block topology is inconsistent")
    channels = _require_int(dimensions.get("channels"), "MH-1 product channels", 1)
    expected_offset = 0
    input_topology_is_valid = len(input_blocks) in (3, 4)
    for block_index, block in enumerate(input_blocks):
        width = 2 * block_index + 1
        input_topology_is_valid = input_topology_is_valid and (
            isinstance(block, Mapping)
            and block.get("index") == block_index
            and _block_identity(block)
            == (channels, block_index, "e" if block_index % 2 == 0 else "o")
            and block.get("components") == width
            and block.get("offset") == expected_offset
        )
        expected_offset += channels * width
    if not input_topology_is_valid:
        raise ValueError("MH-1 product input block topology is inconsistent")
    if final:
        expected_output = [(channels, 0, "e")]
    else:
        # M0 supports every contiguous output band declared by the product.
        # Polar-L retains l=2 descriptors, while the smaller backbones stop at
        # l=1.  Keep scalar-only output reserved for the final M1 contract.
        output_l_max = len(output_blocks) - 1
        if output_l_max < 1 or len(output_blocks) > len(input_blocks):
            raise ValueError("MH-1 product final marker and output topology disagree")
        expected_output = [
            (channels, l_value, "e" if l_value % 2 == 0 else "o")
            for l_value in range(output_l_max + 1)
        ]
    expected_offset = 0
    output_topology_is_valid = len(output_blocks) == len(expected_output)
    for block_index, block in enumerate(output_blocks):
        if block_index >= len(expected_output):
            output_topology_is_valid = False
            break
        width = 2 * expected_output[block_index][1] + 1
        output_topology_is_valid = output_topology_is_valid and (
            isinstance(block, Mapping)
            and block.get("index") == block_index
            and _block_identity(block) == expected_output[block_index]
            and block.get("components") == width
            and block.get("offset") == expected_offset
        )
        expected_offset += channels * width
    if not output_topology_is_valid:
        raise ValueError("MH-1 product final marker and output topology disagree")

    input_l_max = len(input_blocks) - 1
    input_components = (input_l_max + 1) ** 2
    if (
        dimensions.get("angular") != input_components
        or dimensions.get("input") != channels * input_components
        or dimensions.get("output")
        != channels * sum(2 * int(block[1]) + 1 for block in expected_output)
    ):
        raise ValueError("MH-1 product dimensions are inconsistent")
    angular_layout = product.get("angular_layout")
    expected_angular_layout = []
    for block in input_blocks:
        for component in range(int(block["components"])):
            expected_angular_layout.append(
                {
                    "angular_index": len(expected_angular_layout),
                    "component_offset": int(block["offset"]) + component * channels,
                    "channel_stride": 1,
                }
            )
    if angular_layout != expected_angular_layout:
        raise ValueError("MH-1 product angular layout is inconsistent")

    correlation = _require_int(
        product.get("correlation"), "MH-1 product correlation", 1
    )
    if correlation != 3:
        raise ValueError("MH-1 product correlation must be three")
    block_programs = product.get("blocks_program")
    components = product.get("components")
    terms = product.get("terms")
    if (
        not isinstance(block_programs, list)
        or not isinstance(components, list)
        or not isinstance(terms, list)
        or len(block_programs) != len(output_blocks)
    ):
        raise ValueError("MH-1 product compiled topology is inconsistent")

    monomials: dict[int, list[list[int]]] = {
        component: []
        for component in range(sum(2 * int(block[1]) + 1 for block in expected_output))
    }
    expected_term = 0
    expected_coefficient = 0
    expected_component = 0
    for block_index, (block, output_block) in enumerate(
        zip(block_programs, output_blocks)
    ):
        width = 2 * int(output_block["l"]) + 1
        if (
            not isinstance(block, Mapping)
            or block.get("index") != block_index
            or block.get("l") != output_block["l"]
            or block.get("parity") != output_block["parity"]
            or block.get("width") != width
            or block.get("angular_offset") != expected_component
            or block.get("term_begin") != expected_term
        ):
            raise ValueError("MH-1 product block program is inconsistent")
        degree_programs = block.get("degree_programs")
        if (
            not isinstance(degree_programs, list)
            or len(degree_programs) != correlation
            or any(not isinstance(program, Mapping) for program in degree_programs)
        ):
            raise ValueError("MH-1 product degree programs are inconsistent")
        output_axes = 0 if int(output_block["l"]) == 0 else 1
        for degree, program in enumerate(degree_programs, start=1):
            if program.get("degree") != degree:
                raise ValueError("MH-1 product degree programs are inconsistent")
            parameters = _require_int(
                program.get("parameters"),
                "MH-1 product degree-program parameters",
                1,
            )
            u_shape = program.get("u_shape")
            if (
                not isinstance(u_shape, list)
                or len(u_shape) != degree + output_axes + 1
            ):
                raise ValueError("MH-1 product degree-program U shape is inconsistent")
            if any(
                isinstance(extent, bool) or not isinstance(extent, int) or extent <= 0
                for extent in u_shape
            ):
                raise ValueError("MH-1 product degree-program U shape is inconsistent")
            if output_axes and u_shape[0] != width:
                raise ValueError(
                    "MH-1 product degree-program U output width is inconsistent"
                )
            if any(
                u_shape[output_axes + axis] != input_components
                for axis in range(degree)
            ):
                raise ValueError(
                    "MH-1 product degree-program angular shape is inconsistent"
                )
            if u_shape[-1] != parameters:
                raise ValueError(
                    "MH-1 product degree-program U parameter extent is inconsistent"
                )
            weight_shape = program.get("weight_shape")
            if not isinstance(weight_shape, list) or len(weight_shape) != 3:
                raise ValueError(
                    "MH-1 product degree-program weight shape is inconsistent"
                )
            if weight_shape[0] != 1:
                raise ValueError(
                    "MH-1 product degree-program element extent is inconsistent"
                )
            if weight_shape[1] != parameters:
                raise ValueError(
                    "MH-1 product degree-program parameter extent is inconsistent"
                )
            if weight_shape[2] != channels:
                raise ValueError(
                    "MH-1 product degree-program channel extent is inconsistent"
                )

        for block_component in range(width):
            if expected_component >= len(components):
                raise ValueError("MH-1 product component topology is incomplete")
            component = components[expected_component]
            if (
                not isinstance(component, Mapping)
                or component.get("output_block") != block_index
                or component.get("block_component") != block_component
                or component.get("output_channel_stride") != 1
                or component.get("term_begin") != expected_term
            ):
                raise ValueError("MH-1 product component program is inconsistent")
            term_end = _require_int(
                component.get("term_end"), "MH-1 product component term end"
            )
            if term_end < expected_term or term_end > len(terms):
                raise ValueError("MH-1 product component term extent is inconsistent")
            logical_output_component = int(block["angular_offset"]) + block_component
            component_keys = []
            for term_index in range(expected_term, term_end):
                term = terms[term_index]
                if (
                    not isinstance(term, Mapping)
                    or term.get("index") != term_index
                    or term.get("output_block") != block_index
                    or term.get("block_component") != block_component
                ):
                    raise ValueError("MH-1 product term topology is inconsistent")
                degree = _require_int(term.get("degree"), "MH-1 product term degree", 1)
                angular_indices = term.get("angular_indices")
                if (
                    degree > correlation
                    or not isinstance(angular_indices, list)
                    or len(angular_indices) != degree
                    or angular_indices != sorted(angular_indices)
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        or value >= input_components
                        for value in angular_indices
                    )
                ):
                    raise ValueError("MH-1 product monomial is inconsistent")
                component_keys.append((degree, tuple(angular_indices)))
                monomials[logical_output_component].append(list(angular_indices))
            if len(set(component_keys)) != len(component_keys):
                raise ValueError("MH-1 product component contains duplicate terms")
            if component_keys != sorted(component_keys):
                raise ValueError(
                    "MH-1 product terms must use degree-then-lexicographic order"
                )
            expected_term = term_end
            expected_component += 1
        if block.get("term_end") != expected_term:
            raise ValueError("MH-1 product block term extent is inconsistent")
        runtime = block.get("runtime_coefficients")
        expected_count = (expected_term - int(block["term_begin"])) * channels
        if (
            not isinstance(runtime, Mapping)
            or runtime.get("element_count") != 1
            or runtime.get("channel_count") != channels
            or runtime.get("offset") != expected_coefficient
            or runtime.get("count") != expected_count
            or runtime.get("order") != _PRODUCT_COEFFICIENT_ORDER
        ):
            raise ValueError("MH-1 product coefficient extent is inconsistent")
        expected_coefficient += expected_count

    if expected_component != len(components) or expected_term != len(terms):
        raise ValueError("MH-1 product compiled topology has trailing entries")
    if product.get("runtime_coefficient_count") != expected_coefficient:
        raise ValueError("MH-1 product coefficient count is inconsistent")

    builder = make_generated_m1_contract if final else make_standard_m0_contract
    arguments = {
        "channels": channels,
        # Agnostic products have one coefficient element even when the model
        # itself supports several chemical elements.
        "type_count": 1,
        "input_l_max": input_l_max,
        "correlation": correlation,
        "monomials": monomials[0] if final else monomials,
    }
    if not final:
        arguments["output_l_max"] = len(expected_output) - 1
    return builder(**arguments)


def _product_structure_payload(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "input_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["input"]
        ],
        "output_blocks": [
            {"l": block["l"], "parity": block["parity"]}
            for block in descriptor["blocks"]["output"]
        ],
        "correlation": descriptor["correlation"],
        "use_sc": descriptor["use_sc"],
        "use_agnostic_product": descriptor["use_agnostic_product"],
        "feature_layout": descriptor["feature_layout"],
        "angular_layout": descriptor["angular_layout"],
        "terms": [
            {
                "output_block": term["output_block"],
                "block_component": term["block_component"],
                "degree": term["degree"],
                "angular_indices": term["angular_indices"],
            }
            for term in descriptor["terms"]
        ],
        "linear": _linear_structure_payload(descriptor["linear"]),
    }


def _readout_descriptor(
    index: int, definition: Any, *, last: bool, allow_linear_final: bool = False
) -> dict[str, Any]:
    if not isinstance(definition, Mapping):
        raise ValueError(f"readouts[{index}] must be an object")
    # Every layer but the last reads out through a linear block; the last layer
    # reads out through the nonlinear block that produces the energy.  Its bias
    # variant -- a second hidden layer between the two linears -- is the same
    # block with one more dense layer, and the generated node readout serves
    # either.
    readout_class = definition.get("class")
    if not last or (allow_linear_final and readout_class == "LinearReadoutBlock"):
        if readout_class != "LinearReadoutBlock":
            raise ValueError(
                "MH-1 node generation requires a linear readout for every layer "
                "but the last, and a nonlinear readout for the last"
            )
        linear = _linear_descriptor(
            definition.get("linear"), f"readouts[{index}].linear"
        )
        if linear["irreps"]["output"] != "1x0e":
            raise ValueError(f"readouts[{index}] must produce one even scalar")
        return {"index": index, "class": readout_class, "linear": linear}

    if readout_class not in ("NonLinearReadoutBlock", "NonLinearBiasReadoutBlock"):
        raise ValueError(
            "MH-1 node generation requires a linear readout for every layer "
            "but the last, and a nonlinear or bias readout for the last"
        )
    linear_1 = _linear_descriptor(
        definition.get("linear_1"), f"readouts[{index}].linear_1"
    )
    linear_2 = _linear_descriptor(
        definition.get("linear_2"), f"readouts[{index}].linear_2"
    )
    if linear_1["irreps"]["output"] != linear_2["irreps"]["input"]:
        raise ValueError(f"readouts[{index}] hidden irreps are inconsistent")
    if linear_2["irreps"]["output"] != "1x0e":
        raise ValueError(f"readouts[{index}] must produce one even scalar")
    if any(
        int(block["l"]) != 0 or block["parity"] != "e"
        for block in linear_1["blocks"]["output"]
    ):
        raise ValueError(f"readouts[{index}] hidden irreps must be even scalars")
    if definition.get("activation") != "silu":
        raise ValueError(f"readouts[{index}].activation must be 'silu'")
    constants = _activation_constants(
        definition.get("activation_constants"),
        f"readouts[{index}].activation_constants",
    )
    if len(constants) != len(linear_1["blocks"]["output"]):
        raise ValueError(f"readouts[{index}] activation count is inconsistent")
    descriptor = {
        "index": index,
        "class": readout_class,
        "linear_1": linear_1,
        "activation": {"name": "silu", "constants": constants},
        "linear_2": linear_2,
    }
    if readout_class == "NonLinearBiasReadoutBlock":
        # The bias variant's second hidden layer: a square linear between the
        # two activations, carrying its own bias.  Its own width is the first
        # linear's output width (the oracle's `MLP_irreps` for both).
        linear_mid = _linear_descriptor(
            definition.get("linear_mid"), f"readouts[{index}].linear_mid"
        )
        if (
            linear_mid["irreps"]["input"] != linear_1["irreps"]["output"]
            or linear_mid["irreps"]["output"] != linear_2["irreps"]["input"]
        ):
            raise ValueError(f"readouts[{index}].linear_mid is inconsistent")
        descriptor["linear_mid"] = linear_mid
    return descriptor


def _readout_structure_payload(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    if descriptor["class"] == "LinearReadoutBlock":
        return {
            "class": descriptor["class"],
            "linear": _linear_structure_payload(descriptor["linear"]),
        }
    payload = {
        "class": descriptor["class"],
        "linear_1": _linear_structure_payload(descriptor["linear_1"]),
        "activation": descriptor["activation"]["name"],
        "linear_2": _linear_structure_payload(descriptor["linear_2"]),
    }
    if "linear_mid" in descriptor:
        payload["linear_mid"] = _linear_structure_payload(descriptor["linear_mid"])
    return payload


def _runtime_parameter_pack(
    role: str, entries: list[tuple[str, str, Mapping[str, Any] | int]]
) -> dict[str, Any]:
    segments = []
    offset = 0
    for name, kind, definition in entries:
        if kind == "e3_linear":
            if not isinstance(definition, Mapping):
                raise TypeError("e3 linear runtime entries require a descriptor")
            layout = deepcopy(definition["runtime_parameters"])
            count = int(layout["parameter_count"])
            segment = {
                "name": name,
                "kind": kind,
                "offset": offset,
                "count": count,
                "layout": layout,
            }
        elif kind == "affine_mlp":
            if not isinstance(definition, Mapping):
                raise TypeError("affine MLP runtime entries require a descriptor")
            layout = deepcopy(definition["runtime_parameters"])
            count = int(layout["parameter_count"])
            segment = {
                "name": name,
                "kind": kind,
                "offset": offset,
                "count": count,
                "layout": layout,
            }
        else:
            count = int(definition)
            if count <= 0:
                raise ValueError("runtime scalar/coefficient counts must be positive")
            segment = {
                "name": name,
                "kind": kind,
                "offset": offset,
                "count": count,
            }
        segments.append(segment)
        offset += count
    pack = {
        "tag": MH1_NODE_RUNTIME_LAYOUT_TAG,
        "role": role,
        "scalar_type": "float32",
        "segments": segments,
        "parameter_count": offset,
    }
    pack["fingerprint"] = _fingerprint(pack)
    return pack


def _readout_runtime_entries(
    descriptor: Mapping[str, Any],
) -> list[tuple[str, str, Mapping[str, Any] | int]]:
    if descriptor["class"] == "LinearReadoutBlock":
        return [("linear", "e3_linear", descriptor["linear"])]
    entries: list[tuple[str, str, Mapping[str, Any] | int]] = [
        ("linear_1", "e3_linear", descriptor["linear_1"])
    ]
    # The bias variant's second hidden layer sits between the two the plain
    # nonlinear readout carries, and the native node runtime packs the three
    # linears in this order.
    if "linear_mid" in descriptor:
        entries.append(("linear_mid", "e3_linear", descriptor["linear_mid"]))
    entries.append(("linear_2", "e3_linear", descriptor["linear_2"]))
    return entries


def _node_layer_descriptor(
    index: int,
    definition: Any,
    tensor_product: Mapping[str, Any],
    product: Mapping[str, Any],
    readout: Mapping[str, Any],
    input_irreps: str,
    node_embedding: Mapping[str, Any] | None,
    *,
    last: bool,
) -> dict[str, Any]:
    if not isinstance(definition, Mapping):
        raise ValueError(f"interactions[{index}] must be an object")
    linears = {
        "linear_up": _linear_descriptor(
            definition.get("linear_up"), f"interactions[{index}].linear_up"
        ),
        "linear_res": _linear_descriptor(
            definition.get("linear_res"), f"interactions[{index}].linear_res"
        ),
        "skip": _linear_descriptor(
            definition.get("skip_tp"), f"interactions[{index}].skip_tp"
        ),
        "linear_1": _linear_descriptor(
            definition.get("linear_1"), f"interactions[{index}].linear_1"
        ),
        "linear_2": _linear_descriptor(
            definition.get("linear_2"), f"interactions[{index}].linear_2"
        ),
    }
    gate = _gate_descriptor(definition.get("gate"), f"interactions[{index}].gate")
    if linears["linear_up"]["irreps"]["input"] != input_irreps:
        raise ValueError(f"interactions[{index}].linear_up input is inconsistent")
    if linears["skip"]["irreps"]["input"] != input_irreps:
        raise ValueError(f"interactions[{index}].skip_tp input is inconsistent")
    if (
        linears["linear_up"]["irreps"]["output"]
        != tensor_product["irreps"]["irreps_in1"]
    ):
        raise ValueError(f"interactions[{index}].linear_up output is inconsistent")
    if (
        linears["linear_res"]["irreps"]["input"]
        != linears["linear_up"]["irreps"]["output"]
        or linears["linear_res"]["irreps"]["output"] != gate["irreps"]["irreps_in"]
    ):
        raise ValueError(f"interactions[{index}].linear_res is inconsistent")
    if (
        linears["linear_1"]["irreps"]["input"] != tensor_product["irreps"]["irreps_out"]
        or linears["linear_1"]["irreps"]["output"] != gate["irreps"]["irreps_in"]
    ):
        raise ValueError(f"interactions[{index}].linear_1 is inconsistent")
    if (
        linears["linear_2"]["irreps"]["input"] != gate["irreps"]["irreps_out"]
        or linears["linear_2"]["irreps"]["output"] != product["irreps"]["input"]
    ):
        raise ValueError(f"interactions[{index}].linear_2 is inconsistent")
    if linears["skip"]["irreps"]["output"] != product["irreps"]["output"]:
        raise ValueError(f"interactions[{index}].skip_tp output is inconsistent")
    readout_input = (
        readout["linear"]["irreps"]["input"]
        if readout["class"] == "LinearReadoutBlock"
        else readout["linear_1"]["irreps"]["input"]
    )
    if readout_input != product["irreps"]["output"]:
        raise ValueError(f"readouts[{index}] input is inconsistent")

    for name in ("alpha", "beta"):
        _require_finite_number(definition.get(name), f"interactions[{index}].{name}")

    linear_entries: list[tuple[str, str, Mapping[str, Any] | int]] = []
    if node_embedding is not None:
        linear_entries.append(("node_embedding", "e3_linear", node_embedding))
    linear_entries.extend(
        (name, "e3_linear", descriptor) for name, descriptor in linears.items()
    )
    linear_entries.extend(
        [
            ("product_linear", "e3_linear", product["linear"]),
            ("normalization_alpha_beta", "runtime_scalars", 2),
        ]
    )
    packs = {
        "linear": _runtime_parameter_pack(f"layer_{index}.linear", linear_entries),
        "product": _runtime_parameter_pack(
            f"layer_{index}.product",
            [
                (
                    "folded_correlation_coefficients",
                    "product_coefficients",
                    int(product["runtime_coefficient_count"]),
                )
            ],
        ),
        "readout": _runtime_parameter_pack(
            f"layer_{index}.readout", _readout_runtime_entries(readout)
        ),
    }
    return {
        "index": index,
        "input_irreps": input_irreps,
        "output_irreps": product["irreps"]["output"],
        "linears": linears,
        "normalization": {
            "kind": "linear_over_alpha_plus_beta_density_plus_residual",
            "runtime_scalars": ["alpha", "beta"],
        },
        "gate": gate,
        "product": product,
        "readout": readout,
        "runtime_parameter_packs": packs,
        "persistent_state": {
            "feature_layout": "ir_mul",
            # Every layer but the last retains the interaction output its
            # successor consumes; the last layer's output goes straight to its
            # readout, so it is not retained.
            "retain": ["up", "messages", "density"] + ([] if last else ["output"]),
            "recompute_node_local_intermediates_in_reverse": True,
            "node_state_policy": {
                "default": "full-retention-v1",
                "supported": [
                    "full-retention-v1",
                    "recompute-v1",
                    "reuse-adjoints-v1",
                    "retain-interaction-v1",
                ],
                "retained_tensors": {
                    "pre_gate": int(linears["linear_res"]["dimensions"]["output"]),
                    "interaction_output": int(
                        linears["linear_2"]["dimensions"]["output"]
                    ),
                },
            },
        },
        "derivatives": {
            "requires_tp_source_state_adjoint": index > 0,
            "requires_previous_layer_state_adjoint": index > 0,
            "parameter_gradients": False,
            "type_gradients": False,
        },
    }


def _node_program_structure_payload(program: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "tag": program["tag"],
        "feature_layout": program["feature_layout"],
        "embedding": _linear_structure_payload(program["input"]["embedding"]),
        "layers": [
            {
                "index": layer["index"],
                "linears": {
                    name: _linear_structure_payload(descriptor)
                    for name, descriptor in layer["linears"].items()
                },
                "normalization": layer["normalization"]["kind"],
                "gate": _gate_structure_payload(layer["gate"]),
                "product": _product_structure_payload(layer["product"]),
                "readout": _readout_structure_payload(layer["readout"]),
                "persistent_state": layer["persistent_state"],
                "derivatives": layer["derivatives"],
            }
            for layer in program["layers"]
        ],
        "execution": program["execution"],
        "derivatives": program["derivatives"],
    }


def _pre_retention_node_program_structure_payload(
    program: Mapping[str, Any],
) -> dict[str, Any]:
    payload = _node_program_structure_payload(program)
    for layer in payload["layers"]:
        layer.pop("persistent_state")
    return payload


def _node_program_descriptor(
    model_data: Mapping[str, Any],
    tensor_products: list[Mapping[str, Any]],
    *,
    retain_last_product_irreps: bool = False,
) -> dict[str, Any]:
    interactions = model_data.get("interactions")
    products = model_data.get("products")
    readouts = model_data.get("readouts")
    if not isinstance(interactions, list) or not interactions:
        raise ValueError("MH-1 node generation requires at least one interaction")
    if not isinstance(products, list) or len(products) != len(interactions):
        raise ValueError("MH-1 node generation requires one product per interaction")
    if not isinstance(readouts, list) or len(readouts) != len(interactions):
        raise ValueError("MH-1 node generation requires one readout per interaction")
    embedding = _linear_descriptor(model_data.get("node_embedding"), "node_embedding")
    if any(
        int(block["l"]) != 0 or block["parity"] != "e"
        for block in embedding["blocks"]["input"] + embedding["blocks"]["output"]
    ):
        raise ValueError("MH-1 node embedding must contain only even scalars")
    if (
        len(embedding["blocks"]["input"]) != 1
        or len(embedding["blocks"]["output"]) != 1
        or len(embedding["instructions"]) != 1
        or embedding["instructions"][0]["input_block"] != 0
        or embedding["instructions"][0]["output_block"] != 0
    ):
        raise ValueError("MH-1 node embedding must be one direct scalar table lookup")
    product_descriptors = [
        _product_descriptor(
            index,
            product,
            last=index == len(products) - 1,
            keep_last_layer_irreps=retain_last_product_irreps,
        )
        for index, product in enumerate(products)
    ]
    readout_descriptors = [
        _readout_descriptor(
            index,
            readout,
            last=index == len(readouts) - 1,
            # The retained scalar-only, one-layer Polar-S backbone uses a
            # linear energy readout on its sole (and therefore final) layer.
            allow_linear_final=(
                retain_last_product_irreps
                and len(readouts) == 1
                and len(product_descriptors[0]["blocks"]["output"]) == 1
            ),
        )
        for index, readout in enumerate(readouts)
    ]
    layers = []
    input_irreps = embedding["irreps"]["output"]
    for index in range(len(interactions)):
        layer = _node_layer_descriptor(
            index,
            interactions[index],
            tensor_products[index],
            product_descriptors[index],
            readout_descriptors[index],
            input_irreps,
            embedding if index == 0 else None,
            last=index == len(interactions) - 1,
        )
        layers.append(layer)
        input_irreps = layer["output_irreps"]

    runtime_layout = {
        "tag": MH1_NODE_RUNTIME_LAYOUT_TAG,
        "scalar_type": "float32",
        "layers": [
            {
                "index": layer["index"],
                "packs": deepcopy(layer["runtime_parameter_packs"]),
            }
            for layer in layers
        ],
    }
    runtime_layout["fingerprint"] = _fingerprint(runtime_layout)
    native_stages = (model_data.get("native_tree_stage") or {}).get("stages", {})
    tree_species = len(
        model_data.get("model_indices") or model_data.get("atomic_numbers") or ()
    )
    for index, layer in enumerate(layers):
        stage = native_stages.get(f"M{index}") or {}
        num_m = int(stage.get("num_m", 29 if index == 0 else 13))
        channels = int(layer["product"]["dimensions"]["channels"])
        layer["product"]["runtime_tree_species"] = tree_species
        layer["product"]["runtime_tree_weight_count"] = tree_species * num_m * channels
    program = {
        "tag": MH1_NODE_PROGRAM_TAG,
        "layer_count": len(layers),
        "feature_layout": "ir_mul",
        "product_tree_species": tree_species,
        "input": {
            "kind": "runtime_type_embedding_table",
            "type_indexing": "model_element_index_per_node",
            "embedding": embedding,
        },
        "layers": layers,
        "execution": node_execution_schedule(len(layers)),
        "derivatives": deepcopy(_NODE_DERIVATIVES),
        "runtime_layout": runtime_layout,
    }
    program["structure_fingerprint"] = _fingerprint(
        _node_program_structure_payload(program)
    )
    return program


def _affine_mlp_layer_descriptors(definition: Any, name: str) -> list[dict[str, Any]]:
    """Parse one serialized affine-MLP layer chain without dimensional context."""

    if not isinstance(definition, Mapping):
        raise ValueError(f"{name} must be an affine MLP")
    raw_layers = definition.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValueError(f"{name}.layers must be a non-empty list")

    layers = []
    previous_dimension: int | None = None
    for index, raw_layer in enumerate(raw_layers):
        if not isinstance(raw_layer, Mapping):
            raise ValueError(f"{name}.layers[{index}] must be an object")
        layer_type = raw_layer.get("type")
        if layer_type == "linear":
            output_dimension, input_dimension = _tensor_shape(raw_layer, "weight", 2)
            bias_shape = _tensor_shape(raw_layer, "bias", 1)
            if output_dimension <= 0 or input_dimension <= 0:
                raise ValueError(f"{name}.layers[{index}] dimensions must be positive")
            if bias_shape != [output_dimension]:
                raise ValueError(f"{name}.layers[{index}] bias shape is inconsistent")
            descriptor = {
                "index": index,
                "type": "linear",
                "input_dimension": input_dimension,
                "output_dimension": output_dimension,
                "has_bias": True,
            }
        elif layer_type == "layer_norm":
            normalized_shape = _require_shape(
                raw_layer.get("normalized_shape"),
                f"{name}.layers[{index}].normalized_shape",
                1,
            )
            dimension = normalized_shape[0]
            if dimension <= 0:
                raise ValueError(f"{name}.layers[{index}] dimension must be positive")
            if _tensor_shape(raw_layer, "weight", 1) != [dimension] or _tensor_shape(
                raw_layer, "bias", 1
            ) != [dimension]:
                raise ValueError(f"{name}.layers[{index}] affine shape is inconsistent")
            eps = raw_layer.get("eps")
            if isinstance(eps, bool) or not isinstance(eps, (int, float)):
                raise ValueError(f"{name}.layers[{index}].eps must be numeric")
            eps = float(eps)
            if not math.isfinite(eps) or eps <= 0.0:
                raise ValueError(
                    f"{name}.layers[{index}].eps must be finite and positive"
                )
            input_dimension = output_dimension = dimension
            descriptor = {
                "index": index,
                "type": "layer_norm",
                "dimension": dimension,
                "eps": eps,
                "affine": True,
            }
        elif layer_type == "silu":
            if previous_dimension is None:
                raise ValueError(f"{name}.layers[{index}] SiLU cannot be first")
            input_dimension = output_dimension = previous_dimension
            descriptor = {
                "index": index,
                "type": "silu",
                "dimension": previous_dimension,
            }
        else:
            raise ValueError(f"{name}.layers[{index}] has an unsupported type")
        if previous_dimension is not None and input_dimension != previous_dimension:
            raise ValueError(f"{name}.layers[{index}] input dimension is inconsistent")
        previous_dimension = output_dimension
        layers.append(descriptor)
    return layers


def _mlp_descriptor(
    definition: Any,
    *,
    radial_dimension: int,
    source_condition_dimension: int,
    target_condition_dimension: int,
    expected_output_dimension: int,
    name: str,
) -> dict[str, Any]:
    layers = _affine_mlp_layer_descriptors(definition, name)
    if layers[0]["type"] != "linear" or layers[-1]["type"] != "linear":
        raise ValueError(f"{name} must begin and end with linear layers")
    conditioned_input_dimension = (
        radial_dimension + source_condition_dimension + target_condition_dimension
    )
    if layers[0]["input_dimension"] != conditioned_input_dimension:
        raise ValueError(f"{name} conditioned input dimension is inconsistent")
    if layers[-1]["output_dimension"] != expected_output_dimension:
        raise ValueError(f"{name} output dimension is inconsistent")

    prefix_is_identity = len(layers) == 1
    prefix_output_dimension = (
        radial_dimension if prefix_is_identity else int(layers[-1]["input_dimension"])
    )
    return {
        "conditioned_input_dimension": conditioned_input_dimension,
        "dynamic_input_dimension": radial_dimension,
        "source_condition_dimension": source_condition_dimension,
        "target_condition_dimension": target_condition_dimension,
        "layers": layers,
        "factorization": {
            "kind": "conditioned_prefix_final_affine",
            "prefix_layer_count": len(layers) - 1,
            "prefix_is_identity": prefix_is_identity,
            "prefix_output_dimension": prefix_output_dimension,
            "final_affine_input_dimension": prefix_output_dimension,
            "final_affine_output_dimension": expected_output_dimension,
            "conditioned_columns_folded_into_first_affine": True,
        },
    }


def _interaction_structure_payload(
    descriptor: Mapping[str, Any], *, include_density: bool = True
) -> dict[str, Any]:
    payload = {
        "paths": [
            {
                "input_1_l": path["input_1"]["l"],
                "input_2_l": path["input_2"]["l"],
                "output_l": path["output"]["l"],
                "connection_mode": path["connection_mode"],
                "has_weight": path["has_weight"],
                "path_weight": path["path_weight"],
                "sparse_wigner": path["sparse_wigner"],
            }
            for path in descriptor["paths"]
        ],
        "mlp_layer_types": [
            layer["type"] for layer in descriptor["conditioned_mlp"]["layers"]
        ],
        "prefix_is_identity": descriptor["conditioned_mlp"]["factorization"][
            "prefix_is_identity"
        ],
    }
    if include_density:
        payload.update(
            {
                "density_mlp_layer_types": [
                    layer["type"] for layer in descriptor["density_mlp"]["layers"]
                ],
                "density_prefix_is_identity": descriptor["density_mlp"][
                    "factorization"
                ]["prefix_is_identity"],
            }
        )
    return payload


def _semantic_payload(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact parameter-free operator identity without derived hashes."""

    payload = deepcopy(dict(contract))
    payload.pop("semantic_fingerprint", None)
    payload.pop("generation_fingerprint", None)
    payload.pop("structure_fingerprint", None)
    payload.pop("runtime_layout_fingerprint", None)
    for descriptor in payload.get("interactions", []):
        descriptor.pop("generation_fingerprint", None)
        descriptor.pop("structure_fingerprint", None)
    node_program = payload.get("node_program")
    if isinstance(node_program, dict):
        node_program.pop("structure_fingerprint", None)
        runtime_layout = node_program.get("runtime_layout")
        if isinstance(runtime_layout, dict):
            runtime_layout.pop("fingerprint", None)
            for layer in runtime_layout.get("layers", []):
                for pack in layer.get("packs", {}).values():
                    pack.pop("fingerprint", None)
        for layer in node_program.get("layers", []):
            for pack in layer.get("runtime_parameter_packs", {}).values():
                pack.pop("fingerprint", None)
    return payload


def _interaction_descriptor(
    index: int, interaction: Any, radial_dimension: int
) -> dict[str, Any]:
    if not isinstance(interaction, Mapping):
        raise ValueError(f"interactions[{index}] must be an object")
    if interaction.get("class") != _INTERACTION_CLASS:
        raise ValueError(f"interactions[{index}] is not an MH-1 interaction")
    convolution = interaction.get("conv_tp")
    if not isinstance(convolution, Mapping):
        raise ValueError(f"interactions[{index}].conv_tp must be an object")

    irreps = {}
    blocks = {}
    for key in ("irreps_in1", "irreps_in2", "irreps_out"):
        canonical, parsed = _irrep_blocks(
            convolution.get(key), f"interactions[{index}].conv_tp.{key}"
        )
        irreps[key] = canonical
        blocks[key] = parsed
    dimensions = {
        "input_1": sum(
            int(block["multiplicity"]) * int(block["components"])
            for block in blocks["irreps_in1"]
        ),
        "input_2": sum(
            int(block["multiplicity"]) * int(block["components"])
            for block in blocks["irreps_in2"]
        ),
        "output": sum(
            int(block["multiplicity"]) * int(block["components"])
            for block in blocks["irreps_out"]
        ),
    }
    output_mask_shape, output_mask_values = _tensor_values(
        convolution, "output_mask", 1
    )
    if output_mask_shape != [dimensions["output"]]:
        raise ValueError(f"interactions[{index}] output mask shape is inconsistent")

    instructions = convolution.get("instructions")
    if not isinstance(instructions, list) or not instructions:
        raise ValueError(f"interactions[{index}] must contain tensor-product paths")
    paths = []
    weight_offset = 0
    multiplicity: int | None = None
    for path_index, instruction in enumerate(instructions):
        if not isinstance(instruction, Mapping):
            raise ValueError(
                f"interactions[{index}].instructions[{path_index}] is invalid"
            )
        block_indices = {}
        selected_blocks = {}
        for field, irrep_key in (
            ("i_in1", "irreps_in1"),
            ("i_in2", "irreps_in2"),
            ("i_out", "irreps_out"),
        ):
            block_index = _require_int(
                instruction.get(field),
                f"interactions[{index}].instructions[{path_index}].{field}",
            )
            if block_index >= len(blocks[irrep_key]):
                raise ValueError(f"interactions[{index}] path irrep index is invalid")
            block_indices[field] = block_index
            selected_blocks[field] = blocks[irrep_key][block_index]
        source = selected_blocks["i_in1"]
        edge = selected_blocks["i_in2"]
        output = selected_blocks["i_out"]
        path_shape = _require_shape(
            instruction.get("path_shape"),
            f"interactions[{index}].instructions[{path_index}].path_shape",
            2,
        )
        if (
            instruction.get("connection_mode") != "uvu"
            or instruction.get("has_weight") is not True
            or int(edge["multiplicity"]) != 1
            or int(output["multiplicity"]) != int(source["multiplicity"])
            or path_shape != [int(source["multiplicity"]), 1]
        ):
            raise ValueError(
                f"interactions[{index}] is not a tied-channel UVU tensor product"
            )
        if multiplicity is None:
            multiplicity = int(source["multiplicity"])
        elif multiplicity != int(source["multiplicity"]):
            raise ValueError(f"interactions[{index}] UVU multiplicity is not uniform")

        path_weight = instruction.get("path_weight")
        if isinstance(path_weight, bool) or not isinstance(path_weight, (int, float)):
            raise ValueError(f"interactions[{index}] path_weight must be numeric")
        path_weight = float(path_weight)
        if not math.isfinite(path_weight):
            raise ValueError(f"interactions[{index}] path_weight must be finite")
        wigner = instruction.get("wigner_3j")
        if not isinstance(wigner, Mapping):
            raise ValueError(f"interactions[{index}] Wigner tensor is missing")
        wigner_shape = _require_shape(
            wigner.get("shape"),
            f"interactions[{index}].instructions[{path_index}].wigner_3j.shape",
            3,
        )
        expected_shape = [
            int(source["components"]),
            int(edge["components"]),
            int(output["components"]),
        ]
        if wigner_shape != expected_shape:
            raise ValueError(
                f"interactions[{index}] Wigner tensor shape is inconsistent"
            )
        values = wigner.get("values")
        if not isinstance(values, list) or len(values) != math.prod(wigner_shape):
            raise ValueError(
                f"interactions[{index}] Wigner tensor values are inconsistent"
            )
        sparse_terms = []
        for flat, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"interactions[{index}] Wigner coefficients must be numeric"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(
                    f"interactions[{index}] Wigner coefficients must be finite"
                )
            if value == 0.0:
                continue
            b_dimension, c_dimension = wigner_shape[1:]
            a = flat // (b_dimension * c_dimension)
            remainder = flat % (b_dimension * c_dimension)
            b = remainder // c_dimension
            c = remainder % c_dimension
            sparse_terms.append({"a": a, "b": b, "c": c, "coefficient": value})
        if not sparse_terms:
            raise ValueError(f"interactions[{index}] Wigner tensor must not be zero")

        paths.append(
            {
                "index": path_index,
                "input_1": deepcopy(source),
                "input_2": deepcopy(edge),
                "output": deepcopy(output),
                "connection_mode": "uvu",
                "has_weight": True,
                "path_weight": path_weight,
                "path_shape": path_shape,
                "weight_offset": weight_offset,
                "sparse_wigner": {
                    "shape": wigner_shape,
                    "term_count": len(sparse_terms),
                    "ordering": "input_1_component,input_2_component,output_component",
                    "terms": sparse_terms,
                },
            }
        )
        weight_offset += math.prod(path_shape)

    expected_output_mask = [0.0] * dimensions["output"]
    for path in paths:
        output = path["output"]
        for component in range(int(output["components"])):
            for channel in range(int(output["multiplicity"])):
                expected_output_mask[
                    int(output["offset"])
                    + component * int(output["multiplicity"])
                    + channel
                ] = 1.0
    actual_output_mask = [
        _require_finite_number(
            value, f"interactions[{index}].conv_tp.output_mask[{component}]"
        )
        for component, value in enumerate(output_mask_values)
    ]
    if actual_output_mask != expected_output_mask:
        raise ValueError(
            f"interactions[{index}] output mask does not match tensor-product paths"
        )

    source_condition_dimension = _linear_output_dimension(
        interaction.get("source_embedding"),
        f"interactions[{index}].source_embedding",
    )
    target_condition_dimension = _linear_output_dimension(
        interaction.get("target_embedding"),
        f"interactions[{index}].target_embedding",
    )
    conditioned_mlp = _mlp_descriptor(
        interaction.get("conv_tp_weights"),
        radial_dimension=radial_dimension,
        source_condition_dimension=source_condition_dimension,
        target_condition_dimension=target_condition_dimension,
        expected_output_dimension=weight_offset,
        name=f"interactions[{index}].conv_tp_weights",
    )
    density_mlp = _mlp_descriptor(
        interaction.get("density_fn"),
        radial_dimension=radial_dimension,
        source_condition_dimension=source_condition_dimension,
        target_condition_dimension=target_condition_dimension,
        expected_output_dimension=1,
        name=f"interactions[{index}].density_fn",
    )
    descriptor = {
        "index": index,
        "irreps": irreps,
        "dimensions": {
            **dimensions,
            "channels": multiplicity,
            "weight": weight_offset,
            "radial_embedding": radial_dimension,
            "prefix": conditioned_mlp["factorization"]["prefix_output_dimension"],
            "phi": conditioned_mlp["factorization"]["prefix_output_dimension"],
            "density_prefix": density_mlp["factorization"]["prefix_output_dimension"],
            "density_output": density_mlp["factorization"][
                "final_affine_output_dimension"
            ],
            "input_1_angular": dimensions["input_1"] // int(multiplicity),
        },
        "paths": paths,
        "conditioned_mlp": conditioned_mlp,
        "density_mlp": density_mlp,
    }
    descriptor["generation_fingerprint"] = _fingerprint(descriptor)
    descriptor["structure_fingerprint"] = _fingerprint(
        _interaction_structure_payload(descriptor)
    )
    return descriptor


def _radial_descriptor(model_data: Mapping[str, Any]) -> dict[str, Any]:
    radial = model_data.get("radial_embedding")
    if not isinstance(radial, Mapping):
        raise ValueError("radial_embedding must be an object")
    basis = radial.get("basis")
    cutoff = radial.get("cutoff")
    transform = radial.get("distance_transform")
    if not isinstance(basis, Mapping) or basis.get("type") != "bessel":
        raise ValueError("MH1 UVU generation requires a Bessel radial basis")
    radial_shape = _tensor_shape(basis, "weights", 1)
    if radial_shape[0] <= 0:
        raise ValueError("MH1 UVU radial dimension must be positive")
    if not isinstance(cutoff, Mapping) or cutoff.get("type") != "polynomial":
        raise ValueError("MH1 UVU generation requires a polynomial cutoff")
    power = _require_int(cutoff.get("p"), "radial cutoff power", 1)
    radius = cutoff.get("r_max")
    if isinstance(radius, bool) or not isinstance(radius, (int, float)):
        raise ValueError("radial cutoff radius must be numeric")
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("radial cutoff radius must be finite and positive")
    if not isinstance(transform, Mapping) or transform.get("type") not in (
        "none",
        "agnesi",
    ):
        raise ValueError("MH1 UVU distance transform is unsupported")
    return {
        "embedding_dimension": radial_shape[0],
        "basis": {"type": "bessel", "layout": "edge,radial_embedding"},
        "cutoff": {
            "type": "polynomial",
            "apply_to_tensor_product": bool(radial.get("apply_cutoff", True)),
            "r_max": radius,
            "power": power,
        },
        "distance_transform": {"type": transform["type"]},
    }


def _contract_structure_payload(contract: Mapping[str, Any]) -> dict[str, Any]:
    payload = {
        "tag": contract["tag"],
        "interaction_structures": [
            descriptor["structure_fingerprint"]
            for descriptor in contract["interactions"]
        ],
        "radial_basis": contract["radial"]["basis"]["type"],
        "cutoff_type": contract["radial"]["cutoff"]["type"],
        "distance_transform": contract["radial"]["distance_transform"]["type"],
        "layouts": contract["layouts"],
        "derivatives": contract["derivatives"],
    }
    if "node_program" in contract:
        payload["node_program_structure"] = contract["node_program"][
            "structure_fingerprint"
        ]
        payload["runtime_layout_fingerprint"] = contract["runtime_layout_fingerprint"]
    return payload


def _finish_contract_fingerprints(contract: dict[str, Any]) -> dict[str, Any]:
    contract["semantic_fingerprint"] = _fingerprint(_semantic_payload(contract))
    contract["generation_fingerprint"] = _fingerprint(contract)
    contract["structure_fingerprint"] = _fingerprint(
        _contract_structure_payload(contract)
    )
    return contract


def make_execution_mh1_contract(model_data: Mapping[str, Any]) -> dict[str, Any]:
    """Build the parameter-free generated-kernel identity for an MH-1 model."""

    if model_data.get("model_type") not in BACKBONE_MODEL_TYPES:
        raise ValueError(
            "MH1 UVU contracts require a backbone model type "
            f"({', '.join(BACKBONE_MODEL_TYPES)})"
        )
    interactions = model_data.get("interactions")
    if not isinstance(interactions, list) or not interactions:
        raise ValueError("MH1 UVU contracts require at least one interaction")
    radial = _radial_descriptor(model_data)
    descriptors = [
        _interaction_descriptor(index, interaction, radial["embedding_dimension"])
        for index, interaction in enumerate(interactions)
    ]
    contract = {
        "tag": MH1_CONTRACT_TAG,
        "schema": MH1_SCHEMA,
        "version": MH1_SCHEMA_VERSION,
        "interaction_count": len(interactions),
        "interactions": descriptors,
        "radial": radial,
        "layouts": deepcopy(_LAYOUTS),
        "derivatives": deepcopy(_DERIVATIVES),
        "accumulator": {
            "mode": "runtime_precision",
            "native_generated": ["float32"],
            "fallback": ["float32", "float64"],
        },
    }
    return _finish_contract_fingerprints(contract)


def make_execution_mh1_v4_contract(
    model_data: Mapping[str, Any],
    *,
    retain_last_product_irreps: bool = False,
) -> dict[str, Any]:
    """Build the staged complete-node identity without changing active v3 JIT.

    One construction resolves the same parsed model object through every
    consumer (the calculator admission, the walk plan, and each stage render
    payload all share one ``model_data`` identity), and the v4 contract is a
    pure derivation of that frozen mapping, so a single-entry identity memo
    turns the roughly fourteen builds per MH-1 construction into one. A
    different mapping (a second calculator over another model in the same
    process) replaces the entry and rebuilds. The returned contract is
    shared: consumers only read it, and none may mutate it.
    """

    for data, retain, contract in _V4_CONTRACT_MEMO:
        if data is model_data and retain == retain_last_product_irreps:
            return contract
    contract = _build_execution_mh1_v4_contract(
        model_data, retain_last_product_irreps=retain_last_product_irreps
    )
    _V4_CONTRACT_MEMO[:] = [
        entry for entry in _V4_CONTRACT_MEMO if entry[1] != retain_last_product_irreps
    ]
    _V4_CONTRACT_MEMO.append((model_data, retain_last_product_irreps, contract))
    return contract


_V4_CONTRACT_MEMO: list[tuple[Mapping[str, Any], bool, dict[str, Any]]] = []


def _build_execution_mh1_v4_contract(
    model_data: Mapping[str, Any],
    *,
    retain_last_product_irreps: bool = False,
) -> dict[str, Any]:
    """The unmemoized v4 contract build."""

    contract = make_execution_mh1_contract(model_data)
    contract.pop("semantic_fingerprint")
    contract.pop("generation_fingerprint")
    contract.pop("structure_fingerprint")
    contract["tag"] = MH1_V4_CONTRACT_TAG
    contract["version"] = MH1_V4_SCHEMA_VERSION
    contract["node_program"] = _node_program_descriptor(
        model_data,
        contract["interactions"],
        retain_last_product_irreps=retain_last_product_irreps,
    )
    contract["runtime_layout_fingerprint"] = contract["node_program"]["runtime_layout"][
        "fingerprint"
    ]
    return _finish_contract_fingerprints(contract)


def _v3_contract_projection(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Project a version-4 node contract onto the active version-3 identity."""

    v3 = deepcopy(dict(contract))
    for name in (
        "semantic_fingerprint",
        "generation_fingerprint",
        "structure_fingerprint",
        "runtime_layout_fingerprint",
        "node_program",
    ):
        v3.pop(name, None)
    v3["tag"] = _MH1_V3_CONTRACT_TAG
    v3["version"] = _MH1_V3_SCHEMA_VERSION
    return _finish_contract_fingerprints(v3)


def _pre_retention_v4_contract_projection(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Project a current v4 identity onto its exact pre-retention encoding."""

    legacy = deepcopy(dict(contract))
    for name in (
        "semantic_fingerprint",
        "generation_fingerprint",
        "structure_fingerprint",
    ):
        legacy.pop(name, None)
    node_program = legacy["node_program"]
    for layer in node_program["layers"]:
        layer["persistent_state"].pop("node_state_policy")
    node_program["structure_fingerprint"] = _fingerprint(
        _pre_retention_node_program_structure_payload(node_program)
    )
    return _finish_contract_fingerprints(legacy)


def project_execution_mh1_v3_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the exact ABI-v3 identity embedded in a validated v4 model."""

    return _v3_contract_projection(normalize_execution_mh1_v4_contract(contract))


def _v2_contract_projection(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Project a version-3 model contract onto the exact version-2 identity."""

    v2 = deepcopy(dict(contract))
    v2.pop("semantic_fingerprint", None)
    v2.pop("generation_fingerprint", None)
    v2.pop("structure_fingerprint", None)
    v2["tag"] = _MH1_V2_CONTRACT_TAG
    v2["version"] = _MH1_V2_SCHEMA_VERSION
    v2["layouts"] = deepcopy(_LAYOUTS_V2)
    for descriptor in v2["interactions"]:
        descriptor.pop("generation_fingerprint", None)
        descriptor.pop("structure_fingerprint", None)
        descriptor["generation_fingerprint"] = _fingerprint(descriptor)
        descriptor["structure_fingerprint"] = _fingerprint(
            _interaction_structure_payload(descriptor, include_density=True)
        )
    return _finish_contract_fingerprints(v2)


def _legacy_contract_projection(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Project a version-3 model contract onto the exact version-1 identity."""

    legacy = _v2_contract_projection(contract)
    legacy.pop("semantic_fingerprint", None)
    legacy.pop("generation_fingerprint", None)
    legacy.pop("structure_fingerprint", None)
    legacy["tag"] = _MH1_LEGACY_CONTRACT_TAG
    legacy["version"] = _MH1_LEGACY_SCHEMA_VERSION
    for descriptor in legacy["interactions"]:
        descriptor.pop("generation_fingerprint", None)
        descriptor.pop("structure_fingerprint", None)
        descriptor.pop("density_mlp")
        descriptor["dimensions"].pop("density_prefix")
        descriptor["dimensions"].pop("density_output")
        descriptor["generation_fingerprint"] = _fingerprint(descriptor)
        descriptor["structure_fingerprint"] = _fingerprint(
            _interaction_structure_payload(descriptor, include_density=False)
        )
    return _finish_contract_fingerprints(legacy)


def _normalize_execution_mh1_contract_version(
    contract: Mapping[str, Any],
    *,
    tag: str,
    version: int,
    include_density: bool,
    layouts: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = deepcopy(dict(contract))
    supplied_semantic = normalized.pop("semantic_fingerprint", None)
    supplied_generation = normalized.pop("generation_fingerprint", None)
    supplied_structure = normalized.pop("structure_fingerprint", None)
    if normalized.get("tag") != tag:
        raise ValueError(f"MH1 UVU contract tag must be {tag!r}")
    if normalized.get("schema") != MH1_SCHEMA:
        raise ValueError(f"MH1 UVU contract schema must be {MH1_SCHEMA!r}")
    if normalized.get("version") != version:
        raise ValueError(f"MH1 UVU contract version must be {version}")
    interactions = normalized.get("interactions")
    if not isinstance(interactions, list) or not interactions:
        raise ValueError(
            "MH1 UVU contracts require at least one interaction descriptor"
        )
    if normalized.get("interaction_count") != len(interactions):
        raise ValueError("MH1 UVU contract interaction count is inconsistent")
    for index, descriptor in enumerate(interactions):
        if not isinstance(descriptor, dict) or descriptor.get("index") != index:
            raise ValueError("MH1 UVU interactions must use extraction order")
        supplied = descriptor.pop("generation_fingerprint", None)
        structure = descriptor.pop("structure_fingerprint", None)
        expected = _fingerprint(descriptor)
        try:
            expected_structure = _fingerprint(
                _interaction_structure_payload(
                    descriptor, include_density=include_density
                )
            )
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"MH1 UVU interaction {index} descriptor is incomplete"
            ) from error
        if supplied != expected or structure != expected_structure:
            raise ValueError(f"MH1 UVU interaction {index} fingerprint is stale")
        descriptor["generation_fingerprint"] = expected
        descriptor["structure_fingerprint"] = expected_structure
    if normalized.get("layouts") != layouts:
        raise ValueError("MH1 UVU layouts do not match the generated ABI")
    if normalized.get("derivatives") != _DERIVATIVES:
        raise ValueError("MH1 UVU derivative capabilities are unsupported")
    if normalized.get("accumulator") != {
        "mode": "runtime_precision",
        "native_generated": ["float32"],
        "fallback": ["float32", "float64"],
    }:
        raise ValueError("MH1 UVU accumulator capabilities are unsupported")
    expected_semantic = _fingerprint(_semantic_payload(normalized))
    normalized["semantic_fingerprint"] = expected_semantic
    expected_generation = _fingerprint(normalized)
    try:
        expected_structure = _fingerprint(_contract_structure_payload(normalized))
    except (KeyError, TypeError) as error:
        raise ValueError("MH1 UVU contract structure is incomplete") from error
    if supplied_semantic != expected_semantic:
        raise ValueError("MH1 UVU semantic fingerprint is stale")
    if supplied_generation != expected_generation:
        raise ValueError("MH1 UVU generation fingerprint is stale")
    if supplied_structure != expected_structure:
        raise ValueError("MH1 UVU structure fingerprint is stale")
    normalized["generation_fingerprint"] = expected_generation
    normalized["structure_fingerprint"] = expected_structure
    return normalized


def normalize_execution_mh1_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a stored contract and return its canonical representation."""

    return _normalize_execution_mh1_contract_version(
        contract,
        tag=MH1_CONTRACT_TAG,
        version=MH1_SCHEMA_VERSION,
        include_density=True,
        layouts=_LAYOUTS,
    )


def _normalize_runtime_parameter_pack(pack: Mapping[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(dict(pack))
    supplied = normalized.pop("fingerprint", None)
    if normalized.get("tag") != MH1_NODE_RUNTIME_LAYOUT_TAG:
        raise ValueError("MH1 node runtime pack tag is unsupported")
    if normalized.get("scalar_type") != "float32":
        raise ValueError("MH1 node runtime packs require float32")
    if not isinstance(normalized.get("role"), str) or not normalized["role"]:
        raise ValueError("MH1 node runtime pack role is invalid")
    segments = normalized.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("MH1 node runtime pack segments are invalid")
    offset = 0
    for segment in segments:
        if not isinstance(segment, dict) or segment.get("offset") != offset:
            raise ValueError("MH1 node runtime pack offsets are not contiguous")
        count = _require_int(segment.get("count"), "runtime segment count", 1)
        offset += count
    if normalized.get("parameter_count") != offset:
        raise ValueError("MH1 node runtime pack parameter count is inconsistent")
    expected = _fingerprint(normalized)
    if supplied != expected:
        raise ValueError("MH1 node runtime pack fingerprint is stale")
    normalized["fingerprint"] = expected
    return normalized


def _normalize_node_program(program: Mapping[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(dict(program))
    supplied_structure = normalized.pop("structure_fingerprint", None)
    if normalized.get("tag") != MH1_NODE_PROGRAM_TAG:
        raise ValueError("MH1 node-program tag is unsupported")
    layers = normalized.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("MH1 node-program layers are invalid")
    if normalized.get("layer_count") != len(layers):
        raise ValueError("MH1 node-program layer count is inconsistent")
    if normalized.get("feature_layout") != "ir_mul":
        raise ValueError("MH1 node generation requires persistent ir_mul state")
    if normalized.get("execution") != node_execution_schedule(len(layers)):
        raise ValueError("MH1 node execution schedule is unsupported")
    if normalized.get("derivatives") != _NODE_DERIVATIVES:
        raise ValueError("MH1 node derivative capabilities are unsupported")
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict) or layer.get("index") != index:
            raise ValueError("MH1 node-program layers must use extraction order")
        derivatives = layer.get("derivatives")
        if not isinstance(derivatives, dict) or derivatives.get(
            "requires_tp_source_state_adjoint"
        ) is not (index > 0):
            raise ValueError("MH1 node TP source-adjoint ownership is invalid")
        state = layer.get("persistent_state")
        policy = state.get("node_state_policy") if isinstance(state, dict) else None
        expected_policy = {
            "default": "full-retention-v1",
            "supported": [
                "full-retention-v1",
                "recompute-v1",
                "reuse-adjoints-v1",
                "retain-interaction-v1",
            ],
            "retained_tensors": {
                "pre_gate": int(layer["linears"]["linear_res"]["dimensions"]["output"]),
                "interaction_output": int(
                    layer["linears"]["linear_2"]["dimensions"]["output"]
                ),
            },
        }
        if policy != expected_policy:
            raise ValueError("MH1 node-state retention policy is unsupported")
        packs = layer.get("runtime_parameter_packs")
        if not isinstance(packs, dict) or set(packs) != {
            "linear",
            "product",
            "readout",
        }:
            raise ValueError("MH1 node runtime parameter packs are incomplete")
        layer["runtime_parameter_packs"] = {
            name: _normalize_runtime_parameter_pack(pack)
            for name, pack in packs.items()
        }

    runtime_layout = normalized.get("runtime_layout")
    if not isinstance(runtime_layout, dict):
        raise ValueError("MH1 node runtime layout is missing")
    supplied_runtime = runtime_layout.pop("fingerprint", None)
    if runtime_layout.get("tag") != MH1_NODE_RUNTIME_LAYOUT_TAG:
        raise ValueError("MH1 node runtime layout tag is unsupported")
    if runtime_layout.get("scalar_type") != "float32":
        raise ValueError("MH1 node runtime layout requires float32")
    layout_layers = runtime_layout.get("layers")
    if not isinstance(layout_layers, list) or len(layout_layers) != len(layers):
        raise ValueError("MH1 node runtime layout layers are invalid")
    for index, layout_layer in enumerate(layout_layers):
        if not isinstance(layout_layer, dict) or layout_layer.get("index") != index:
            raise ValueError("MH1 node runtime layout order is invalid")
        packs = layout_layer.get("packs")
        if not isinstance(packs, dict) or set(packs) != {
            "linear",
            "product",
            "readout",
        }:
            raise ValueError("MH1 node runtime layout packs are incomplete")
        layout_layer["packs"] = {
            name: _normalize_runtime_parameter_pack(pack)
            for name, pack in packs.items()
        }
        if layout_layer["packs"] != layers[index]["runtime_parameter_packs"]:
            raise ValueError("MH1 node runtime layout disagrees with layer packs")
    expected_runtime = _fingerprint(runtime_layout)
    if supplied_runtime != expected_runtime:
        raise ValueError("MH1 node runtime layout fingerprint is stale")
    runtime_layout["fingerprint"] = expected_runtime

    expected_structure = _fingerprint(_node_program_structure_payload(normalized))
    if supplied_structure != expected_structure:
        raise ValueError("MH1 node-program structure fingerprint is stale")
    normalized["structure_fingerprint"] = expected_structure
    return normalized


def normalize_execution_mh1_v4_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the staged complete-node contract and its runtime pack layout."""

    normalized = deepcopy(dict(contract))
    runtime_layout_fingerprint = normalized.get("runtime_layout_fingerprint")
    node_program = normalized.get("node_program")
    if not isinstance(node_program, Mapping):
        raise ValueError("MH1 v4 contract is missing its node program")
    normalized["node_program"] = _normalize_node_program(node_program)
    expected_runtime = normalized["node_program"]["runtime_layout"]["fingerprint"]
    if runtime_layout_fingerprint != expected_runtime:
        raise ValueError("MH1 contract runtime layout fingerprint is stale")
    return _normalize_execution_mh1_contract_version(
        normalized,
        tag=MH1_V4_CONTRACT_TAG,
        version=MH1_V4_SCHEMA_VERSION,
        include_density=True,
        layouts=_LAYOUTS,
    )


def validate_execution_mh1_contract_for_model(
    model_data: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate model binding, upgrading exact version-1/2 contracts to version 3."""

    expected = make_execution_mh1_contract(model_data)
    if contract.get("tag") == _MH1_LEGACY_CONTRACT_TAG:
        normalized_legacy = _normalize_execution_mh1_contract_version(
            contract,
            tag=_MH1_LEGACY_CONTRACT_TAG,
            version=_MH1_LEGACY_SCHEMA_VERSION,
            include_density=False,
            layouts=_LAYOUTS_V2,
        )
        if normalized_legacy != _legacy_contract_projection(expected):
            raise ValueError(
                "the embedded Execution MH1_UVU contract does not match the model "
                "definition"
            )
        return expected

    if contract.get("tag") == _MH1_V2_CONTRACT_TAG:
        normalized_v2 = _normalize_execution_mh1_contract_version(
            contract,
            tag=_MH1_V2_CONTRACT_TAG,
            version=_MH1_V2_SCHEMA_VERSION,
            include_density=True,
            layouts=_LAYOUTS_V2,
        )
        if normalized_v2 != _v2_contract_projection(expected):
            raise ValueError(
                "the embedded Execution MH1_UVU contract does not match the model "
                "definition"
            )
        return expected

    normalized = normalize_execution_mh1_contract(contract)
    if normalized != expected:
        raise ValueError(
            "the embedded Execution MH1_UVU contract does not match the model "
            "definition"
        )
    return normalized


def validate_execution_mh1_v4_contract_for_model(
    model_data: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    retain_last_product_irreps: bool = False,
) -> dict[str, Any]:
    """Validate v4 or upgrade an exact model-bound legacy identity to current v4."""

    expected = make_execution_mh1_v4_contract(
        model_data,
        retain_last_product_irreps=retain_last_product_irreps,
    )
    if contract.get("tag") in {
        _MH1_LEGACY_CONTRACT_TAG,
        _MH1_V2_CONTRACT_TAG,
        _MH1_V3_CONTRACT_TAG,
    }:
        normalized_v3 = validate_execution_mh1_contract_for_model(model_data, contract)
        if normalized_v3 != _v3_contract_projection(expected):
            raise ValueError(
                "the embedded Execution MH1_UVU contract does not match the model "
                "definition"
            )
        return expected
    if contract == _pre_retention_v4_contract_projection(expected):
        return expected
    normalized = normalize_execution_mh1_v4_contract(contract)
    if normalized != expected:
        raise ValueError(
            "the embedded Execution MH1_UVU contract does not match the model "
            "definition"
        )
    return normalized


def maybe_make_execution_mh1_contract(
    model_data: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a generated contract when the existing MH-1 model is compatible."""

    try:
        return make_execution_mh1_contract(model_data)
    except (KeyError, TypeError, ValueError):
        return None


def maybe_make_execution_mh1_v4_contract(
    model_data: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return the staged node contract for the existing supported MH-1 family."""

    try:
        return make_execution_mh1_v4_contract(model_data)
    except (KeyError, TypeError, ValueError):
        return None
