"""Project the MH-1 v4 node contract to MH1 pipeline packet V1 extents.

The packet identity ``symmetrix.mh1-pipeline/3`` is single-sourced here on
the Python side; the native ``mh1_pipeline_packet.{hpp,cpp}``
single-sources the same literal, and :func:`mh1_pipeline_identity` fails
closed when the two drift (the ABI-4 Python<->native enforcement
pattern).  Two independent projections feed native admission:

- :func:`mh1_packet_extents` walks the v4 contract descriptors;
- :func:`mh1_model_extents` recomputes every axis from the raw serialized
  model tensors (weight/bias/output-mask lengths, irrep signatures, the
  Bessel basis, and a direct nonzero scan of the symmetric-contraction U
  tensors).

``admit_mh1_pipeline_packet`` validates packet extents against bundle
topology and loaded model in native code, which names the offending
parameter and both values on every mismatch.
"""

from __future__ import annotations

import json
import re
from math import prod
from typing import Any, Mapping

MH1_PIPELINE_ABI_TAG = "symmetrix.mh1-pipeline/3"
MH1_PIPELINE_ABI_VERSION = 2

LAYER_COUNT = 2
MH1_VARIABLE_PIPELINE_ABI_TAG = "symmetrix.mh1-pipeline/4"
MH1_VARIABLE_PIPELINE_ABI_VERSION = 4
SCALAR_AXES = (
    "layers",
    "types",
    "l_max",
    "radial",
    # Species count of the raw product tree: a packet-global scalar that
    # sizes each layer's `product_tree_weights` arena.
    "product_tree_species",
)
LAYER_AXES = (
    "channels",
    "edge_channels",
    "product_correlation",
    "node_embedding",
    "linear_up",
    "linear_res",
    "skip",
    "linear_1",
    "linear_2",
    "product_linear",
    "folded_correlation_coefficients",
    "product_tree_weights",
    "normalization_alpha_beta",
    "gate_scalars",
    "gate_channels",
    "readout",
    "conditioned_mlp",
    "density_mlp",
)

_IRREPS_BLOCK = re.compile(r"(\d+)x([0-9])([eo])")


def _native():
    import symmetrix

    return symmetrix


def _irreps_blocks(signature: Any, name: str) -> list[tuple[int, int, str]]:
    """Parse an irrep signature into (multiplicity, l, parity) blocks."""

    if not isinstance(signature, str):
        raise ValueError(f"{name} must be an irrep signature")
    compact = signature.replace(" ", "")
    blocks: list[tuple[int, int, str]] = []
    position = 0
    for part in compact.split("+") if compact else []:
        match = _IRREPS_BLOCK.fullmatch(part)
        if match is None:
            raise ValueError(f"{name} has an unsupported irrep block {part!r}")
        blocks.append((int(match.group(1)), int(match.group(2)), match.group(3)))
        position += int(match.group(1)) * (2 * int(match.group(2)) + 1)
    return blocks


def _dimension(blocks: list[tuple[int, int, str]]) -> int:
    return sum(multiplicity * (2 * l + 1) for multiplicity, l, _ in blocks)


def _angular_dimension(blocks: list[tuple[int, int, str]]) -> int:
    """Per-channel angular width: components summed without multiplicity."""

    return sum(2 * l + 1 for _, l, _ in blocks)


def _tensor_count(tensor: Any, name: str) -> int:
    if not isinstance(tensor, Mapping) or "shape" not in tensor:
        raise ValueError(f"{name} must be a serialized tensor")
    shape = tensor["shape"]
    values = tensor.get("values")
    if not isinstance(shape, list) or not isinstance(values, list):
        raise ValueError(f"{name} must carry a shape and values")
    if len(values) != prod(shape):
        raise ValueError(f"{name}.values are inconsistent with its shape")
    return len(values)


def _linear_parameter_count(linear: Any, name: str) -> int:
    """Runtime parameters of one serialized e3 linear: weights + bias + mask."""

    if not isinstance(linear, Mapping):
        raise ValueError(f"{name} must be a serialized e3nn linear")
    return (
        _tensor_count(linear.get("weight"), f"{name}.weight")
        + _tensor_count(linear.get("bias"), f"{name}.bias")
        + _tensor_count(linear.get("output_mask"), f"{name}.output_mask")
    )


def _mlp_parameter_count(mlp: Any, name: str) -> int:
    """Affine parameters of a serialized conditioned MLP descriptor."""

    if not isinstance(mlp, Mapping):
        raise ValueError(f"{name} must be an affine MLP descriptor")
    total = 0
    for index, layer in enumerate(mlp.get("layers") or ()):
        if not isinstance(layer, Mapping):
            raise ValueError(f"{name}.layers[{index}] must be an object")
        kind = layer.get("type")
        if kind == "linear":
            total += _tensor_count(
                layer.get("weight"), f"{name}.layers[{index}].weight"
            ) + _tensor_count(layer.get("bias"), f"{name}.layers[{index}].bias")
        elif kind == "layer_norm":
            total += _tensor_count(
                layer.get("weight"), f"{name}.layers[{index}].weight"
            ) + _tensor_count(layer.get("bias"), f"{name}.layers[{index}].bias")
        elif kind != "silu":
            raise ValueError(f"{name}.layers[{index}] has an unsupported type")
    return total


def _identity(layers: int) -> str:
    if layers not in (1, 2, 3):
        raise ValueError("MH1 pipeline packets require one to three layers")
    return (
        MH1_PIPELINE_ABI_TAG if layers == LAYER_COUNT else MH1_VARIABLE_PIPELINE_ABI_TAG
    )


def mh1_pipeline_identity(layers: int = LAYER_COUNT) -> str:
    """Return the packet identity after the fail-closed native cross-check."""

    information = _native()._mh1_pipeline_information(layers)
    identity = information["identity"]
    if identity != _identity(layers):
        raise ValueError(
            "the native MH1 pipeline packet identity "
            f"{identity!r} does not match the Python literal "
            f"{_identity(layers)!r}"
        )
    return identity


def mh1_pipeline_fields(layers: int = LAYER_COUNT) -> list[dict[str, Any]]:
    """Native dynamic-field table (name, type, axis, layer)."""

    return list(_native()._mh1_pipeline_information(layers)["fields"])


def mh1_packet_field_elements(extents: Mapping[str, Any]) -> dict[str, int]:
    """Logical element count of every packet arena at the declared extents."""

    mh1_pipeline_identity(extents["layers"])
    return dict(_native()._mh1_pipeline_field_elements(extents))


def _contract_block_lists(
    contract: Mapping[str, Any],
) -> list[list[tuple[int, int, str]]]:
    node_program = contract["node_program"]
    block_lists = [
        node_program["input"]["embedding"]["blocks"]["input"],
        node_program["input"]["embedding"]["blocks"]["output"],
    ]
    for layer in node_program["layers"]:
        for linear in layer["linears"].values():
            block_lists.append(linear["blocks"]["input"])
            block_lists.append(linear["blocks"]["output"])
        for blocks in layer["gate"]["blocks"].values():
            block_lists.append(blocks)
        block_lists.append(layer["product"]["blocks"]["input"])
        block_lists.append(layer["product"]["blocks"]["output"])
        block_lists.append(layer["product"]["linear"]["blocks"]["input"])
        block_lists.append(layer["product"]["linear"]["blocks"]["output"])
        readout = layer["readout"]
        for key in ("linear", "linear_1", "linear_2"):
            if key in readout:
                block_lists.append(readout[key]["blocks"]["input"])
                block_lists.append(readout[key]["blocks"]["output"])
    for interaction in contract["interactions"]:
        for path in interaction["paths"]:
            for key in ("input_1", "input_2", "output"):
                block = path[key]
                block_lists.append(
                    [(block["multiplicity"], block["l"], block["parity"])]
                )
    return block_lists


def _block_l(block: Any) -> int:
    if isinstance(block, Mapping):
        return int(block["l"])
    return block[1]


def _contract_l_max(contract: Mapping[str, Any]) -> int:
    return max(
        (
            _block_l(block)
            for blocks in _contract_block_lists(contract)
            for block in blocks
        ),
        default=0,
    )


def _mlp_parameter_count_from_contract(mlp: Mapping[str, Any]) -> int:
    total = 0
    for layer in mlp["layers"]:
        if layer["type"] == "linear":
            total += int(layer["output_dimension"]) * int(
                layer["input_dimension"]
            ) + int(layer["output_dimension"])
        elif layer["type"] == "layer_norm":
            total += 2 * int(layer["dimension"])
    return total


def mh1_packet_extents(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Project a v4 MH1 contract onto MH1 pipeline packet V1 extents."""

    node_program = contract["node_program"]
    depth = int(node_program["layer_count"])
    if len(node_program["layers"]) != depth or len(contract["interactions"]) != depth:
        raise ValueError("MH1 node program and interaction depths disagree")
    embedding = node_program["input"]["embedding"]
    layer_channels = {
        int(layer["index"]): int(layer["linears"]["linear_up"]["dimensions"]["input"])
        for layer in node_program["layers"]
    }
    layer_edge_channels: list[int] = []
    for interaction in contract["interactions"]:
        multiplicities = {
            int(path["input_1"]["multiplicity"]) for path in interaction["paths"]
        }
        if len(multiplicities) != 1:
            raise ValueError(
                "MH1 pipeline packets require a tied channel width within each "
                "interaction layer"
            )
        # The derived `channels` field must agree with the tie itself: a
        # hand-edited contract that carries one number in `dimensions` and
        # another in its paths would otherwise reach the packet verbatim and
        # be caught only by the model projection's cross-check.
        declared = int(interaction["dimensions"]["channels"])
        if declared != multiplicities.pop():
            raise ValueError(
                "MH1 pipeline packets require a tied channel width within each "
                "interaction layer"
            )
        layer_edge_channels.append(declared)
    extents: dict[str, Any] = {
        "identity": _identity(depth),
        "layers": int(node_program["layer_count"]),
        "types": int(embedding["dimensions"]["input"]),
        "channels": max(layer_channels.values()),
        "l_max": _contract_l_max(contract),
        "radial": int(contract["radial"]["embedding_dimension"]),
        "edge_channels": max(layer_edge_channels),
        "product_tree_species": int(node_program["product_tree_species"]),
    }
    for layer in node_program["layers"]:
        index = int(layer["index"])
        readout = layer["readout"]
        # M2.2 composed readout arenas: layer 0 carries `q` [CN]; layer 1
        # carries U^T, V^T [CN][H], B [T][H], w2 [H], and c [1].
        linear_head = index == 0 or index + 1 < depth
        linear0 = readout["linear"] if linear_head else readout["linear_1"]
        l0_blocks = [
            block
            for block in linear0["blocks"]["input"]
            if int(block["components"]) == 1
        ]
        if len(l0_blocks) != 1:
            raise ValueError(
                "MH1 composed readout needs exactly one l = 0 readout input "
                "block per layer"
            )
        readout_cn = int(l0_blocks[0]["multiplicity"])
        if linear_head:
            readout_parameters = readout_cn
        else:
            hidden = int(linear0["dimensions"]["output"])
            has_mid = "linear_mid" in readout
            readout_parameters = (
                depth * readout_cn * hidden
                + int(extents["types"]) * hidden
                + (hidden * hidden + hidden if has_mid else 0)
                + hidden
                + 1
            )
        interaction = contract["interactions"][index]
        extents[f"layer_{index}"] = {
            "channels": layer_channels[index],
            "edge_channels": layer_edge_channels[index],
            "product_correlation": int(layer["product"]["correlation"]),
            "node_embedding": (
                int(embedding["runtime_parameters"]["parameter_count"])
                if index == 0
                else 0
            ),
            "product_tree_weights": int(layer["product"]["runtime_tree_weight_count"]),
            "linear_up": int(
                layer["linears"]["linear_up"]["runtime_parameters"]["parameter_count"]
            ),
            "linear_res": int(
                layer["linears"]["linear_res"]["runtime_parameters"]["parameter_count"]
            ),
            "skip": int(
                layer["linears"]["skip"]["runtime_parameters"]["parameter_count"]
            ),
            "linear_1": int(
                layer["linears"]["linear_1"]["runtime_parameters"]["parameter_count"]
            ),
            "linear_2": int(
                layer["linears"]["linear_2"]["runtime_parameters"]["parameter_count"]
            ),
            "product_linear": int(
                layer["product"]["linear"]["runtime_parameters"]["parameter_count"]
            ),
            "folded_correlation_coefficients": int(
                layer["product"]["runtime_coefficient_count"]
            ),
            "normalization_alpha_beta": 2,
            "gate_scalars": int(layer["gate"]["dimensions"]["irreps_scalars"]),
            "gate_channels": int(layer["gate"]["dimensions"]["irreps_gates"]),
            "readout": readout_parameters,
            "conditioned_mlp": _mlp_parameter_count_from_contract(
                interaction["conditioned_mlp"]
            ),
            "density_mlp": _mlp_parameter_count_from_contract(
                interaction["density_mlp"]
            ),
        }
    return extents


def _model_irrep_signatures(model_data: Mapping[str, Any]) -> list[tuple[str, str]]:
    signatures: list[tuple[str, str]] = []
    for key in ("irreps_in", "irreps_out"):
        signatures.append((f"node_embedding.{key}", model_data["node_embedding"][key]))
    for index, interaction in enumerate(model_data["interactions"]):
        for key in (
            "linear_up",
            "linear_res",
            "skip_tp",
            "linear_1",
            "linear_2",
            "source_embedding",
            "target_embedding",
        ):
            for side in ("irreps_in", "irreps_out"):
                signatures.append(
                    (f"interactions[{index}].{key}.{side}", interaction[key][side])
                )
        for key in ("irreps_in1", "irreps_in2", "irreps_out"):
            signatures.append(
                (
                    f"interactions[{index}].conv_tp.{key}",
                    interaction["conv_tp"][key],
                )
            )
        for key in (
            "irreps_in",
            "irreps_out",
            "irreps_scalars",
            "irreps_gates",
            "irreps_gated",
        ):
            signatures.append(
                (f"interactions[{index}].gate.{key}", interaction["gate"][key])
            )
    for index, product in enumerate(model_data["products"]):
        for key in ("node_feats_irreps", "target_irreps"):
            signatures.append((f"products[{index}].{key}", product[key]))
        symmetric = product["symmetric_contractions"]
        for key in ("irreps_in", "irreps_out"):
            signatures.append(
                (f"products[{index}].symmetric_contractions.{key}", symmetric[key])
            )
        for side in ("irreps_in", "irreps_out"):
            signatures.append(
                (f"products[{index}].linear.{side}", product["linear"][side])
            )
    for index, readout in enumerate(model_data["readouts"]):
        for key in ("linear", "linear_1", "linear_2"):
            if readout.get(key) is None:
                continue
            for side in ("irreps_in", "irreps_out"):
                signatures.append(
                    (f"readouts[{index}].{key}.{side}", readout[key][side])
                )
    return signatures


def _model_l_max(model_data: Mapping[str, Any]) -> int:
    return max(
        (
            l
            for _, signature in _model_irrep_signatures(model_data)
            for _, l, _ in _irreps_blocks(signature, "model irreps")
        ),
        default=0,
    )


def _folded_coefficient_count(product: Mapping[str, Any], name: str) -> int:
    """Count folded U-times-contraction-weight coefficients from raw tensors.

    Independent re-derivation of the contract's runtime coefficient count:
    scans the serialized U tensors for nonzero (degree, angular tuple)
    terms exactly as the monolith's conditioning does, then sizes the
    per-term channel rows.
    """

    symmetric = product.get("symmetric_contractions")
    if not isinstance(symmetric, Mapping):
        raise ValueError(f"{name}.symmetric_contractions must be an object")
    input_blocks = _irreps_blocks(symmetric.get("irreps_in"), f"{name}.irreps_in")
    output_blocks = _irreps_blocks(symmetric.get("irreps_out"), f"{name}.irreps_out")
    if not input_blocks or not output_blocks:
        raise ValueError(f"{name} contraction irreps are empty")
    channels = input_blocks[0][0]
    angular = _angular_dimension(input_blocks)
    contractions = symmetric.get("contractions")
    if not isinstance(contractions, list) or len(contractions) != len(output_blocks):
        raise ValueError(f"{name} contraction outputs are inconsistent")
    total = 0
    for block_index, (raw, output_block) in enumerate(zip(contractions, output_blocks)):
        correlation = raw.get("correlation")
        if not isinstance(correlation, int) or isinstance(correlation, bool):
            raise ValueError(
                f"{name}.contractions[{block_index}].correlation is invalid"
            )
        u_tensors = raw.get("u_tensors")
        weights_max = raw.get("weights_max")
        if not isinstance(u_tensors, list) or len(u_tensors) != correlation:
            raise ValueError(f"{name} contraction U tensors are inconsistent")
        # Agnostic products keep one coefficient element per channel row;
        # weights_max carries shape [elements, parameters, channels].
        element_count = weights_max["shape"][0]
        width = 2 * output_block[1] + 1
        terms: set[tuple[int, int, tuple[int, ...]]] = set()
        for degree in range(1, correlation + 1):
            u = u_tensors[degree - 1]
            shape = u.get("shape") if isinstance(u, Mapping) else None
            values = u.get("values") if isinstance(u, Mapping) else None
            if not isinstance(shape, list) or not isinstance(values, list):
                raise ValueError(
                    f"{name}.contractions[{block_index}].u_tensors[{degree - 1}]"
                    " must be a serialized tensor"
                )
            parameters = shape[-1]
            tuple_count = angular**degree
            output_axes = 0 if output_block[1] == 0 else 1
            if output_axes and shape[0] != width:
                raise ValueError(f"{name} U output shape is inconsistent")
            for tuple_index in range(tuple_count):
                for component in range(width):
                    value_base = (
                        component * tuple_count * parameters if output_axes else 0
                    ) + tuple_index * parameters
                    if any(
                        values[value_base + parameter] != 0.0
                        for parameter in range(parameters)
                    ):
                        remainder = tuple_index
                        angular_indices = [0] * degree
                        for axis in range(degree - 1, -1, -1):
                            angular_indices[axis] = remainder % angular
                            remainder //= angular
                        terms.add((component, degree, tuple(sorted(angular_indices))))
        total += len(terms) * element_count * channels
    return total


def mh1_model_extents(model_data: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute packet extents from the raw serialized model tensors."""

    interactions = model_data["interactions"]
    products = model_data["products"]
    readouts = model_data["readouts"]
    depth = len(interactions)
    if len(products) != depth or len(readouts) != depth:
        raise ValueError("MH1 pipeline depth does not match products and readouts")
    radial = _tensor_count(
        model_data["radial_embedding"]["basis"]["weights"],
        "radial_embedding.basis.weights",
    )
    layer_channels = [
        _dimension(
            _irreps_blocks(
                interaction["linear_up"]["irreps_in"],
                f"interactions[{index}].linear_up.irreps_in",
            )
        )
        for index, interaction in enumerate(interactions)
    ]
    layer_edge_channels: list[int] = []
    for index, interaction in enumerate(interactions):
        multiplicities = {
            block[0]
            for block in _irreps_blocks(
                interaction["conv_tp"]["irreps_in1"],
                f"interactions[{index}].conv_tp.irreps_in1",
            )
        }
        if len(multiplicities) != 1:
            raise ValueError(
                "MH1 pipeline packets require a tied channel width within each "
                "interaction layer"
            )
        layer_edge_channels.append(multiplicities.pop())
    # The tree's species axis is packet-global; each layer's tree arena is
    # sized from its own edge width below.
    tree_species = len(
        model_data.get("model_indices") or model_data.get("atomic_numbers") or ()
    )
    native_stages = (model_data.get("native_tree_stage") or {}).get("stages", {})
    extents: dict[str, Any] = {
        "identity": _identity(depth),
        "layers": depth,
        "types": len(model_data["atomic_numbers"]),
        "channels": max(layer_channels),
        "l_max": _model_l_max(model_data),
        "radial": radial,
        "edge_channels": max(layer_edge_channels),
        "product_tree_species": tree_species,
    }
    for index in range(depth):
        interaction = interactions[index]
        product = products[index]
        readout = readouts[index]
        gate_blocks = _irreps_blocks(
            interaction["gate"]["irreps_scalars"],
            f"interactions[{index}].gate.irreps_scalars",
        )
        gate_channel_blocks = _irreps_blocks(
            interaction["gate"]["irreps_gates"],
            f"interactions[{index}].gate.irreps_gates",
        )
        # M2.2 composed readout arenas: layer 0 carries `q` [CN]; layer 1
        # carries U^T, V^T [CN][H], B [T][H], w2 [H], and c [1], plus Wmid
        # [H][H] and bmid [H] when the readout class has the mid linear. CN is
        # the single l = 0 readout input block's multiplicity and H the first
        # nonlinear readout linear's output width — the same quantities
        # `mh1_packet_extents` derives from the projected contract, which sizes
        # the mid arena from the packet's own `linear_mid` entry.
        linear_head = index == 0 or index + 1 < depth
        linear0 = readout["linear"] if linear_head else readout["linear_1"]
        l0_blocks = [
            block
            for block in _irreps_blocks(
                linear0["irreps_in"], f"readouts[{index}].linear.irreps_in"
            )
            if block[1] == 0
        ]
        if len(l0_blocks) != 1:
            raise ValueError(
                "MH1 composed readout needs exactly one l = 0 readout input "
                "block per layer"
            )
        readout_cn = l0_blocks[0][0]
        if linear_head:
            readout_parameters = readout_cn
        else:
            hidden = _dimension(
                _irreps_blocks(
                    linear0["irreps_out"],
                    f"readouts[{index}].linear_1.irreps_out",
                )
            )
            # The class, not the extra tensors, selects the mid linear: the
            # contract builder emits `linear_mid` only for the bias class, and
            # the native reducer refuses a plain class that carries one.
            has_mid = readout.get("class") == "NonLinearBiasReadoutBlock"
            readout_parameters = (
                depth * readout_cn * hidden
                + int(extents["types"]) * hidden
                + (hidden * hidden + hidden if has_mid else 0)
                + hidden
                + 1
            )
        native_stage = native_stages.get(f"M{index}") or {}
        native_weights = native_stage.get("weights")
        tree_num_m = int(native_stage.get("num_m", 29 if index == 0 else 13))
        tree_channels = (
            len(native_weights[0][0]) if native_weights else layer_edge_channels[index]
        )
        extents[f"layer_{index}"] = {
            "channels": layer_channels[index],
            "edge_channels": layer_edge_channels[index],
            "product_correlation": int(
                product["symmetric_contractions"]["contractions"][0]["correlation"]
            ),
            "product_tree_weights": tree_species * tree_num_m * tree_channels,
            "node_embedding": (
                _linear_parameter_count(model_data["node_embedding"], "node_embedding")
                if index == 0
                else 0
            ),
            "linear_up": _linear_parameter_count(
                interaction["linear_up"], f"interactions[{index}].linear_up"
            ),
            "linear_res": _linear_parameter_count(
                interaction["linear_res"], f"interactions[{index}].linear_res"
            ),
            "skip": _linear_parameter_count(
                interaction["skip_tp"], f"interactions[{index}].skip_tp"
            ),
            "linear_1": _linear_parameter_count(
                interaction["linear_1"], f"interactions[{index}].linear_1"
            ),
            "linear_2": _linear_parameter_count(
                interaction["linear_2"], f"interactions[{index}].linear_2"
            ),
            "product_linear": _linear_parameter_count(
                product["linear"], f"products[{index}].linear"
            ),
            "folded_correlation_coefficients": _folded_coefficient_count(
                product, f"products[{index}]"
            ),
            "normalization_alpha_beta": 2,
            "gate_scalars": _dimension(gate_blocks),
            "gate_channels": _dimension(gate_channel_blocks),
            "readout": readout_parameters,
            "conditioned_mlp": _mlp_parameter_count(
                interaction["conv_tp_weights"],
                f"interactions[{index}].conv_tp_weights",
            ),
            "density_mlp": _mlp_parameter_count(
                interaction["density_fn"], f"interactions[{index}].density_fn"
            ),
        }
    return extents


def admit_mh1_pipeline_packet(
    packet_extents: Mapping[str, Any],
    bundle_topology: Mapping[str, Any],
    model_extents: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit packet extents against bundle topology and loaded model.

    Runs the native three-party admission, which rejects descriptively
    (parameter named, both values) on any mismatch. The identity
    cross-check runs first and fails closed on Python<->native drift.
    """

    mh1_pipeline_identity(packet_extents["layers"])
    return dict(
        _native()._mh1_pipeline_admit(packet_extents, bundle_topology, model_extents)
    )


MH1_SEQUENCE_VERSION = "symmetrix.mh1-sequence/3"
MH1_VARIABLE_SEQUENCE_VERSION = "symmetrix.mh1-sequence/4"


def mh1_pipeline_sequence_manifest(layers: int = LAYER_COUNT) -> dict[str, Any]:
    """Native MH1 sequence v3 table, after the fail-closed version check."""

    manifest = json.loads(_native()._mh1_pipeline_sequence(layers))
    expected = (
        MH1_SEQUENCE_VERSION if layers == LAYER_COUNT else MH1_VARIABLE_SEQUENCE_VERSION
    )
    version = manifest["sequence_version"]
    if version != expected or manifest["layer_count"] != layers:
        raise ValueError(
            "the native MH1 sequence version "
            f"{version!r} does not match the Python literal "
            f"{expected!r}"
        )
    return manifest


def mh1_pipeline_sequence_version(layers: int = LAYER_COUNT) -> str:
    """Return the MH1 sequence version after the fail-closed cross-check."""

    return mh1_pipeline_sequence_manifest(layers)["sequence_version"]


def mh1_pipeline_artifact_stages(layers: int = LAYER_COUNT) -> list[str]:
    """The bundle's required stage order (sequence v3 artifact slots)."""

    return list(mh1_pipeline_sequence_manifest(layers)["artifact_stages"])


def mh1_pipeline_interlude_stages(layers: int = LAYER_COUNT) -> list[str]:
    """The sequence's native interlude dispatch points (sequence v3: ``e``)."""

    return list(mh1_pipeline_sequence_manifest(layers)["interlude_stages"])


def mh1_pipeline_executed_stages(layers: int = LAYER_COUNT) -> list[str]:
    """The executed walk order (live artifact slots plus the interlude).

    Superseded artifact slots stay in `mh1_pipeline_artifact_stages()` (the
    bundle must declare them) but the executor skips their launch, so the
    walk's reported order is this list, in sequence order.
    """

    return list(mh1_pipeline_sequence_manifest(layers)["executed_stages"])


def mh1_pipeline_superseded_stages(layers: int = LAYER_COUNT) -> list[str]:
    """The artifact slots the walk reports as skipped (sequence supersession)."""

    return list(mh1_pipeline_sequence_manifest(layers)["superseded_stages"])


def mh1_pipeline_bundle_json(
    topology: Mapping[str, Any],
    stages: list[Mapping[str, Any]],
    *,
    sequence_version: str | None = None,
) -> dict[str, Any]:
    """Project an MH1 bundle manifest from the sequence and stage requests.

    The bundle is the executor's admission input: the sequence version it was
    prepared for, the declared topology, and one stage request per artifact
    slot in sequence order. ``sequence_version`` defaults to this sequence;
    passing a different literal produces exactly the incompatible bundle the
    native admission must reject, so the rejection is testable without
    hand-building a manifest.
    """

    return {
        "sequence_version": (
            mh1_pipeline_sequence_version(topology["layers"])
            if sequence_version is None
            else sequence_version
        ),
        "topology": dict(topology),
        "stages": [dict(stage) for stage in stages],
    }


def mh1_pipeline_stage_request(
    stage: str,
    kind: str,
    layer: int,
    *,
    variant: str = "default",
    artifact_id: str | None = None,
    path: str | None = None,
    cache_key: str | None = None,
    stage_fingerprint: str | None = None,
    access: str | None = None,
    access_sha256: str | None = None,
    topology: Mapping[str, Any] | None = None,
    target: str = "host",
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """One admitted stage request, with placeholders that pass admission.

    The digests are fixed 64-digit hex literals and the access declaration is a
    minimal JSON object, so a test that only varies ``stage``/``kind``/
    ``layer`` (or, for the empty-slot case, an explicitly empty identity) does
    not have to build a real artifact. ``topology``/``target``/
    ``artifact_sha256`` are the artifact-local identity the M3 loader verifies;
    admission only requires them to be well-formed, so the defaults keep a
    manifest that never reaches a loader constructible.
    """

    digest = "0" * 64
    return {
        "stage": stage,
        "kind": kind,
        "layer": int(layer),
        "variant": variant,
        "artifact_id": f"mh1.{stage}" if artifact_id is None else artifact_id,
        "path": (f"/tmp/mh1-qualification/{stage}.so" if path is None else path),
        "cache_key": digest if cache_key is None else cache_key,
        "stage_fingerprint": (
            digest if stage_fingerprint is None else stage_fingerprint
        ),
        "access": '{"mode": "read"}' if access is None else access,
        "access_sha256": digest if access_sha256 is None else access_sha256,
        "topology": {} if topology is None else dict(topology),
        "target": target,
        "artifact_sha256": digest if artifact_sha256 is None else artifact_sha256,
    }


def admit_mh1_pipeline_bundle(
    bundle: Mapping[str, Any],
    packet_extents: Mapping[str, Any],
    model_extents: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit an MH1 bundle against packet extents and the loaded model.

    Sequence version, stage order, per-stage identity, and the three-party
    packet/bundle/model admission all run natively; the Python sequence
    literal is cross-checked first and fails closed on drift.
    """

    mh1_pipeline_sequence_version(packet_extents["layers"])
    mh1_pipeline_identity(packet_extents["layers"])
    return dict(
        _native()._mh1_pipeline_admit_bundle(bundle, packet_extents, model_extents)
    )


def load_mh1_pipeline_bundle(
    evaluator: Any,
    bundle: Mapping[str, Any],
    packet_extents: Mapping[str, Any],
    model_extents: Mapping[str, Any],
    *,
    return_manifest: bool = True,
) -> dict[str, Any] | None:
    """Load one admitted MH1 stage bundle into an MH1 evaluator (M3 Task 1).

    The native loader runs the same three-party admission as the executor and
    then loads one module per artifact slot through the kind-5 acceptance path
    (single entry point, embedded kind/stage-code/topology/artifact identity,
    descriptor, and the artifact's own cache record). The Python literals are
    cross-checked first, so a Python<->native drift fails here instead of in
    the loader. Nothing in production evaluation calls this yet: the execution
    flip is a later M3 task.
    """

    mh1_pipeline_sequence_version(packet_extents["layers"])
    mh1_pipeline_identity(packet_extents["layers"])
    evaluator._load_mh1_pipeline_bundle(bundle, packet_extents, model_extents)
    if return_manifest:
        return dict(evaluator.mh1_pipeline_bundle_manifest)
    return None


def execute_mh1_pipeline(
    bundle: Mapping[str, Any],
    packet_extents: Mapping[str, Any],
    model_extents: Mapping[str, Any],
    *,
    launch_stage=None,
    dispatch_interlude=None,
    payload=None,
) -> dict[str, Any]:
    """Walk an admitted bundle through the native sequence executor.

    The walk always reports its dispatch accounting (executed order, launches,
    interludes) and carries one payload object through every slot:
    ``launch_stage(artifact_index, entry, payload)`` and
    ``dispatch_interlude(slot_index, entry, payload)`` receive the same
    ``payload`` for the whole walk, so a native interlude and the stage that
    follows it share buffers in both directions. Passing a payload created
    earlier (``result_payload`` from a previous walk) continues the same
    carrier; the returned ``payload`` is the walk's. Production MH1 execution
    stays on the whole-module path until the M3 execution flip.
    """

    mh1_pipeline_sequence_version(packet_extents["layers"])
    mh1_pipeline_identity(packet_extents["layers"])
    return dict(
        _native()._mh1_pipeline_execute(
            bundle,
            packet_extents,
            model_extents,
            launch_stage,
            dispatch_interlude,
            payload,
        )
    )
