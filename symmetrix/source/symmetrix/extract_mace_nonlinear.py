"""Serialization for MACE nonlinear-residual interaction models.

The original Symmetrix JSON schema (named v1 here) stores a heavily fused
two-layer MACE graph.
`RealAgnosticResidualNonLinearInteractionBlock` has a different differentiable
graph, so this module records its e3nn metadata and learned tensors directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .mace_nonlinear_execution_contract import (
    MH1_CONTRACT_KEY,
    maybe_make_execution_mh1_contract,
)
from .mh1_pipeline_projection import (
    MH1_NATIVE_TREE_STAGE_CARRIER,
    MH1_NATIVE_TREE_STAGE_SCHEMA,
    MH1_NATIVE_TREE_STAGE_VERSION,
    MH1_PRODUCT_TREE_PLAN_ORDER,
    native_tree_arrays_digest,
    native_tree_source_digest,
    qualified_tree_plan,
)

torch = None
o3 = None


def _load_torch_dependencies() -> None:
    global torch, o3
    if torch is not None:
        return
    import torch as torch_module

    safe_globals = getattr(torch_module.serialization, "safe_globals", None)
    if safe_globals is None:
        from e3nn import o3 as o3_module
    else:
        with safe_globals([slice]):
            from e3nn import o3 as o3_module
    torch = torch_module
    o3 = o3_module


def _tensor(value: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "values": value.detach().cpu().numpy(force=True).reshape(-1).tolist(),
    }


def _instructions(module) -> list[dict[str, Any]]:
    serialized = []
    for instruction in module.instructions:
        if getattr(instruction, "i_in", 0) == -1:
            # e3nn biased linears append a bias pseudo-path (i_in == -1); the
            # bias tensor itself is serialized separately below.
            continue
        entry = {}
        for name in (
            "i_in",
            "i_in1",
            "i_in2",
            "i_out",
            "connection_mode",
            "has_weight",
            "path_weight",
            "path_shape",
        ):
            if hasattr(instruction, name):
                value = getattr(instruction, name)
                entry[name] = list(value) if isinstance(value, tuple) else value
        serialized.append(entry)
    return serialized


def _linear(module) -> dict[str, Any]:
    return {
        "irreps_in": str(module.irreps_in),
        "irreps_out": str(module.irreps_out),
        "instructions": _instructions(module),
        "weight": _tensor(module.weight),
        "bias": _tensor(module.bias),
        "output_mask": _tensor(module.output_mask),
    }


def _readout(readout) -> dict[str, Any]:
    output = {
        "class": type(readout).__name__,
        "linear": _linear(readout.linear) if hasattr(readout, "linear") else None,
        "linear_1": _linear(readout.linear_1) if hasattr(readout, "linear_1") else None,
        "linear_2": _linear(readout.linear_2) if hasattr(readout, "linear_2") else None,
        "activation": "silu" if hasattr(readout, "non_linearity") else None,
        "activation_constants": [
            float(activation.cst) for activation in readout.non_linearity.acts
        ]
        if hasattr(readout, "non_linearity")
        else None,
    }
    # Preserve the established ordinary MH-1 JSON byte-for-byte. Backbones
    # with a biased nonlinear readout add this third linear stage, while
    # standard nonlinear readouts must not acquire a null field.
    if hasattr(readout, "linear_mid"):
        output["linear_mid"] = _linear(readout.linear_mid)
    return output


def extract_mace_nonlinear_head_payload(model) -> dict[str, Any]:
    """Serialize only quantities selected by ``remove_pt_head``."""

    return {
        "atomic_energies": _tensor(model.atomic_energies_fn.atomic_energies),
        "scale_shift": {
            "scale": _tensor(model.scale_shift.scale),
            "shift": _tensor(model.scale_shift.shift),
        },
        "readouts": [_readout(readout) for readout in model.readouts],
    }


def _tensor_product(module) -> dict[str, Any]:
    output = {
        "irreps_in1": str(module.irreps_in1),
        "irreps_in2": str(module.irreps_in2),
        "irreps_out": str(module.irreps_out),
        "instructions": _instructions(module),
        "weight": _tensor(module.weight),
        "output_mask": _tensor(module.output_mask),
    }
    # e3nn does not retain its generated Wigner tensors as module buffers.  Store
    # them explicitly so evaluating this schema never imports e3nn at runtime.
    for instruction in output["instructions"]:
        in1 = module.irreps_in1[instruction["i_in1"]].ir.l
        in2 = module.irreps_in2[instruction["i_in2"]].ir.l
        out = module.irreps_out[instruction["i_out"]].ir.l
        instruction["wigner_3j"] = _tensor(
            o3.wigner_3j(in1, in2, out).to(
                dtype=module.weight.dtype,
                device=module.weight.device,
            )
        )
    return output


def _affine_mlp(module) -> dict[str, Any]:
    layers = []
    for layer in module.net:
        if isinstance(layer, torch.nn.Linear):
            layers.append(
                {
                    "type": "linear",
                    "weight": _tensor(layer.weight),
                    "bias": _tensor(layer.bias),
                }
            )
        elif isinstance(layer, torch.nn.LayerNorm):
            layers.append(
                {
                    "type": "layer_norm",
                    "normalized_shape": list(layer.normalized_shape),
                    "eps": float(layer.eps),
                    "weight": _tensor(layer.weight),
                    "bias": _tensor(layer.bias),
                }
            )
        elif isinstance(layer, torch.nn.SiLU):
            layers.append({"type": "silu"})
        else:
            raise RuntimeError(
                "Native nonlinear-MACE extraction only supports Linear, LayerNorm, and SiLU radial MLP layers; "
                f"found {type(layer).__module__}.{type(layer).__name__}."
            )
    return {"layers": layers}


def _gate(module) -> dict[str, Any]:
    if hasattr(module, "act_scalars") and hasattr(module, "act_gates"):
        scalar_activations = [activation.f for activation in module.act_scalars.acts]
        gate_activations = [activation.f for activation in module.act_gates.acts]
        scalar_constants = [
            float(activation.cst) for activation in module.act_scalars.acts
        ]
        gate_constants = [float(activation.cst) for activation in module.act_gates.acts]
        mul = _tensor_product(module.mul)
    elif all(
        hasattr(module, name)
        for name in ("_act_scalar", "_scalar_cst", "_act_gate", "_gate_cst")
    ):
        if bool(getattr(module, "_layout_is_ir_mul", False)):
            raise RuntimeError(
                "Native nonlinear-MACE extraction requires mul_ir gate layout."
            )
        scalar_activations = [module._act_scalar]
        gate_activations = [module._act_gate]
        scalar_constants = [float(module._scalar_cst)] * len(module.irreps_scalars)
        gate_constants = [float(module._gate_cst)] * len(module.irreps_gated)
        mul = _tensor_product(
            o3.ElementwiseTensorProduct(module.irreps_gated, module.irreps_gates)
        )
    else:
        raise RuntimeError(
            "Native nonlinear-MACE extraction requires an e3nn Gate or compatible "
            "MACE GatedEquivariantBlock."
        )

    if not all(
        activation is torch.nn.functional.silu for activation in scalar_activations
    ):
        raise RuntimeError(
            "Native nonlinear-MACE extraction requires SiLU scalar gate activations."
        )
    supported_sigmoids = (torch.sigmoid, torch.nn.functional.sigmoid)
    if not all(activation in supported_sigmoids for activation in gate_activations):
        raise RuntimeError(
            "Native nonlinear-MACE extraction requires sigmoid tensor gate activations."
        )
    return {
        "irreps_in": str(module.irreps_in),
        "irreps_out": str(module.irreps_out),
        "irreps_scalars": str(module.irreps_scalars),
        "irreps_gates": str(module.irreps_gates),
        "irreps_gated": str(module.irreps_gated),
        "mul": mul,
        "scalar_activation": "silu",
        "scalar_activation_constants": scalar_constants,
        "gate_activation": "sigmoid",
        "gate_activation_constants": gate_constants,
    }


def _interaction(interaction) -> dict[str, Any]:
    return {
        "class": type(interaction).__name__,
        "node_feats_irreps": str(interaction.node_feats_irreps),
        "target_irreps": str(interaction.target_irreps),
        "hidden_irreps": str(interaction.hidden_irreps),
        "edge_irreps": str(interaction.edge_irreps),
        "avg_num_neighbors": float(interaction.avg_num_neighbors),
        "alpha": float(interaction.alpha.detach().cpu()),
        "beta": float(interaction.beta.detach().cpu()),
        "source_embedding": _linear(interaction.source_embedding),
        "target_embedding": _linear(interaction.target_embedding),
        "linear_up": _linear(interaction.linear_up),
        "skip_tp": _linear(interaction.skip_tp),
        "linear_res": _linear(interaction.linear_res),
        "linear_1": _linear(interaction.linear_1),
        "linear_2": _linear(interaction.linear_2),
        "conv_tp": _tensor_product(interaction.conv_tp),
        "conv_tp_weights": _affine_mlp(interaction.conv_tp_weights),
        "density_fn": _affine_mlp(interaction.density_fn),
        "gate": _gate(interaction.equivariant_nonlin),
    }


def _product(product) -> dict[str, Any]:
    contractions = []
    for contraction in product.symmetric_contractions.contractions:
        contractions.append(
            {
                "correlation": int(contraction.correlation),
                "weights": [_tensor(weight) for weight in contraction.weights],
                "weights_max": _tensor(contraction.weights_max),
                "u_tensors": [
                    _tensor(contraction.U_tensors(nu))
                    for nu in range(1, contraction.correlation + 1)
                ],
            }
        )
    return {
        "node_feats_irreps": str(product.linear.irreps_in),
        "target_irreps": str(product.linear.irreps_out),
        "use_sc": bool(product.use_sc),
        "use_agnostic_product": bool(getattr(product, "use_agnostic_product", False)),
        "linear": _linear(product.linear),
        "symmetric_contractions": {
            "irreps_in": str(product.symmetric_contractions.irreps_in),
            "irreps_out": str(product.symmetric_contractions.irreps_out),
            "contractions": contractions,
        },
    }


def _native_tree_tables(
    module,
    layer: int,
    elements: Sequence[int],
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """One contraction's upstream ``B``/``M`` tables in ``Tables`` order.

    Faithful port of the upstream Symmetrix 0.3.0 exporter's
    ``symmetric_contraction`` (MIT; see ``foundation_pipeline_export.py`` for
    the license text). This is the exporter's native weight transform, not a
    fold of the composed product polynomial: the least squares below solves
    the tree-basis coefficients ``R`` from the module's own ``U`` tensors and
    contracts them with the checkpoint's own contraction weights. The product
    and basis lists are emitted in the upstream plan order and are never
    re-sorted; only ``weights`` depends on the checkpoint.

    ``elements`` selects the contraction-weight rows to contract: one row for
    an agnostic product (all species share it), or one row per exported
    species otherwise.
    """

    _load_torch_dependencies()
    multiplicities = [int(multiplicity) for multiplicity, _ in module.irreps_in]
    if len(set(multiplicities)) != 1:
        raise RuntimeError(
            "the native tree stage requires a uniform input channel multiplicity"
        )
    channels = multiplicities[0]
    input_components = sum(2 * ir.l + 1 for _, ir in module.irreps_in)
    output_components = sum(2 * ir.l + 1 for _, ir in module.irreps_out)
    irreps_in = [ir for _, ir in module.irreps_in]
    irreps_out = [ir for _, ir in module.irreps_out]
    offsets = np.cumsum([0] + [2 * ir.l + 1 for ir in irreps_in])
    correlation = module.contractions[0].correlation

    nodes = [
        dict(l=ir.l, p=ir.p, depth=1, j=j, parent=None, cg=[], poly=[])
        for j, ir in enumerate(irreps_in)
    ]
    for j, node in enumerate(nodes):
        node["poly"] = [{(offsets[j] + m,): 1.0} for m in range(2 * node["l"] + 1)]
    targets = {(ir.l, ir.p) for ir in irreps_out}
    for depth in range(2, correlation + 1):
        for node in [item for item in nodes if item["depth"] == depth - 1]:
            for j, ir in enumerate(irreps_in):
                if depth == 2 and j < node["j"]:
                    continue
                for level in range(abs(node["l"] - ir.l), node["l"] + ir.l + 1):
                    parity = node["p"] * ir.p
                    if depth == correlation and (level, parity) not in targets:
                        continue
                    wigner = o3.wigner_3j(
                        node["l"], ir.l, level, dtype=torch.float64
                    ).numpy()
                    cg = [
                        (M, m1, m2, wigner[m1, m2, M])
                        for m1, m2, M in zip(*np.nonzero(np.abs(wigner) > 1e-12))
                    ]
                    poly = [{} for _ in range(2 * level + 1)]
                    for M, m1, m2, coefficient in cg:
                        for monomial, value in node["poly"][m1].items():
                            key = tuple(sorted(monomial + (offsets[j] + m2,)))
                            poly[M][key] = poly[M].get(key, 0.0) + coefficient * value
                    if any(
                        abs(value) > 1e-12
                        for component in poly
                        for value in component.values()
                    ):
                        nodes.append(
                            dict(
                                l=level,
                                p=parity,
                                depth=depth,
                                j=j,
                                parent=node,
                                cg=cg,
                                poly=poly,
                            )
                        )

    used: set[int] = set()

    def cost(node) -> int:
        if node["parent"] is None or id(node) in used:
            return 0
        return len(node["cg"]) + cost(node["parent"])

    basis = []
    for output_index, ir in enumerate(irreps_out):
        for depth in range(1, correlation + 1):
            u_matrix = (
                module.contractions[output_index].U_tensors(depth).numpy(force=True)
            )
            u_matrix = u_matrix.reshape(2 * ir.l + 1, *u_matrix.shape[-depth - 1 :])
            if not u_matrix.any():
                continue
            pool = [
                node
                for node in nodes
                if node["depth"] == depth and (node["l"], node["p"]) == (ir.l, ir.p)
            ]
            nonzero = list(zip(*np.nonzero(u_matrix)))
            monomials = {
                monomial
                for node in pool
                for component in node["poly"]
                for monomial in component
            }
            monomials |= {tuple(sorted(index[1:-1])) for index in nonzero}
            monomial_index = {
                monomial: position
                for position, monomial in enumerate(sorted(monomials))
            }

            def row(poly):
                result = np.zeros((2 * ir.l + 1) * len(monomial_index))
                for component, values in enumerate(poly):
                    for monomial, value in values.items():
                        result[
                            component * len(monomial_index) + monomial_index[monomial]
                        ] += value
                return result

            q_matrix = np.zeros((0, (2 * ir.l + 1) * len(monomial_index)))
            chosen = []
            while True:
                best = None
                for node in pool:
                    vector = row(node["poly"])
                    residual = vector - q_matrix.T @ (q_matrix @ vector)
                    independent = np.linalg.norm(residual) > 1e-8 * np.linalg.norm(
                        vector
                    )
                    if independent and (best is None or cost(node) < best[0]):
                        best = (cost(node), node, residual)
                if best is None:
                    break
                q_matrix = np.vstack([q_matrix, best[2] / np.linalg.norm(best[2])])
                chosen.append(best[1])
                node = best[1]
                while node["parent"] is not None:
                    used.add(id(node))
                    node = node["parent"]
            value_matrix = np.zeros(
                (u_matrix.shape[-1], (2 * ir.l + 1) * len(monomial_index))
            )
            for index in nonzero:
                value_matrix[
                    index[-1],
                    index[0] * len(monomial_index)
                    + monomial_index[tuple(sorted(index[1:-1]))],
                ] += u_matrix[index]
            basis_matrix = np.array([row(node["poly"]) for node in chosen])
            solved = np.linalg.lstsq(basis_matrix.T, value_matrix.T, rcond=None)[0]
            if (
                np.abs(basis_matrix.T @ solved - value_matrix.T).max()
                > tolerance * np.abs(value_matrix).max()
            ):
                raise RuntimeError(
                    f"M{layer}: the coupling trees do not span MACE's basis"
                )
            contraction = module.contractions[output_index]
            weight = (
                contraction.weights_max
                if depth == correlation
                else contraction.weights[correlation - 1 - depth]
            ).numpy(force=True)[elements]
            for basis_index, node in enumerate(chosen):
                basis.append(
                    (
                        output_index,
                        node,
                        np.einsum("e,aek->ak", solved[basis_index], weight),
                    )
                )

    values = {
        id(node): offsets[j] + np.arange(2 * node["l"] + 1)
        for j, node in enumerate(nodes[: len(irreps_in)])
    }
    num_values = int(offsets[-1])
    terms: dict[tuple[int, int, int], float] = {}
    for node in nodes:
        if id(node) not in used:
            continue
        values[id(node)] = num_values + np.arange(2 * node["l"] + 1)
        num_values += 2 * node["l"] + 1
        for M, m1, m2, coefficient in node["cg"]:
            destination = int(values[id(node)][M])
            left = int(values[id(node["parent"])][m1])
            right = int(offsets[node["j"]] + m2)
            key = (destination, min(left, right), max(left, right))
            terms[key] = terms.get(key, 0.0) + float(coefficient)

    output_offsets = np.cumsum([0] + [2 * ir.l + 1 for ir in irreps_out])
    weights = np.stack([weight for _, _, weight in basis], axis=1)
    if (
        weights.ndim != 3
        or weights.shape[1] != len(basis)
        or weights.shape[2] != channels
    ):
        raise RuntimeError(
            "the native tree weights must be [species][basis][channels]; got "
            f"{weights.shape}"
        )
    return {
        "num_b": len(terms),
        "num_m": len(basis),
        "num_values": num_values,
        "channels": int(channels),
        "input_components": int(input_components),
        "output_components": int(output_components),
        "input_irreps": str(module.irreps_in),
        "output_irreps": str(module.irreps_out),
        "products": [list(key) for key in terms],
        "coefficients": list(terms.values()),
        "basis": [
            [int(output_offsets[output]), int(values[id(node)][0]), 2 * node["l"] + 1]
            for output, node, _ in basis
        ],
        "weights": weights.tolist(),
    }


def _assert_stage_matches_plan(
    stage: Mapping[str, Any], plan: Mapping[str, Any], layer: int
) -> None:
    """Refuse an export whose native tables disagree with the qualified plan."""

    if stage["products"] != [list(row) for row in plan["products"]]:
        raise RuntimeError(
            f"M{layer}: native tree products do not match the qualified "
            "upstream plan"
        )
    if stage["basis"] != [list(row) for row in plan["basis"]]:
        raise RuntimeError(
            f"M{layer}: native tree basis does not match the qualified " "upstream plan"
        )
    for key in ("num_b", "num_m", "num_values"):
        if stage[key] != int(plan[key]):
            raise RuntimeError(
                f"M{layer}: native tree {key} is {stage[key]}, expected "
                f"{int(plan[key])} from the qualified upstream plan"
            )
    if [float(np.float32(value)) for value in stage["coefficients"]] != [
        float(np.float32(value)) for value in plan["coefficients"]
    ]:
        raise RuntimeError(
            f"M{layer}: native tree coefficients do not match the qualified "
            "upstream plan"
        )


def _native_tree_stage(
    model,
    model_indices: Sequence[int],
    serialized: Mapping[str, Any],
) -> dict[str, Any]:
    """The versioned native tree block attached to the MH1 model JSON.

    Each stage is bound to the serialized head/contraction source by
    ``source_digest`` and to its own arrays by ``arrays_digest``. When the
    model's topology is one the qualified plan covers, the stage must equal
    that plan before the JSON is written; other topologies still carry their
    native tables and fail closed at projection time.
    """

    stages: dict[str, Any] = {}
    agnostic_layers = [
        int(product.symmetric_contractions.contractions[0].weights_max.shape[0]) == 1
        for product in model.products
    ]
    species_agnostic = all(agnostic_layers)
    for layer, (product, agnostic) in enumerate(
        zip(model.products, agnostic_layers, strict=True)
    ):
        module = product.symmetric_contractions
        if species_agnostic:
            elements = [0]
        elif agnostic:
            # A mixed block is species-dependent overall; emit the agnostic
            # layer's one row once per species so every stage has the same
            # species-axis policy the block declares.
            elements = [0] * len(model_indices)
        else:
            elements = [int(index) for index in model_indices]
        stage = _native_tree_tables(module, layer, elements)
        symmetric = serialized["products"][layer]["symmetric_contractions"]
        plan = qualified_tree_plan(symmetric)
        if plan is not None:
            _assert_stage_matches_plan(stage, plan, layer)
        stage["source_digest"] = native_tree_source_digest(serialized, layer)
        stage["arrays_digest"] = native_tree_arrays_digest(stage)
        stages[f"M{layer}"] = stage
    return {
        "schema": MH1_NATIVE_TREE_STAGE_SCHEMA,
        "version": MH1_NATIVE_TREE_STAGE_VERSION,
        "plan_order": MH1_PRODUCT_TREE_PLAN_ORDER,
        "carrier": MH1_NATIVE_TREE_STAGE_CARRIER,
        "source": "native_checkpoint",
        "species_agnostic": species_agnostic,
        "stages": stages,
    }


def extract_mace_nonlinear_data(
    model,
    atomic_numbers: list[int] | None = None,
    num_spline_points: int | None = None,
) -> dict[str, Any]:
    """Return a full-domain versioned schema for nonlinear residual MACE models.

    ``atomic_numbers`` is retained as a compatibility argument for direct
    callers; a nonempty value is rejected because MH-1 parameters are defined
    over the complete checkpoint species domain. ``num_spline_points``, when
    given, is written to ``radial_embedding`` and sets the node count of the
    runtime pair-spline table (the runtime default is 256).
    """
    _load_torch_dependencies()
    from mace.modules.blocks import RealAgnosticResidualNonLinearInteractionBlock

    if not model.interactions or not all(
        isinstance(interaction, RealAgnosticResidualNonLinearInteractionBlock)
        for interaction in model.interactions
    ):
        raise RuntimeError(
            "MACE_Nonlinear JSON requires every interaction to be "
            "RealAgnosticResidualNonLinearInteractionBlock."
        )
    if len(model.products) != len(model.interactions):
        raise RuntimeError(
            "MACE_Nonlinear model has mismatched interaction and product counts."
        )
    if hasattr(model, "joint_embedding") or hasattr(model, "embedding_readout"):
        raise RuntimeError(
            "Native nonlinear-MACE extraction does not support joint_embedding or embedding_readout."
        )
    if bool(getattr(model, "use_last_readout_only", False)):
        raise RuntimeError(
            "Native nonlinear-MACE extraction does not support use_last_readout_only models."
        )
    if len(model.readouts) != len(model.interactions):
        raise RuntimeError(
            "MACE_Nonlinear model has mismatched interaction and readout counts."
        )
    if getattr(model, "pair_repulsion", False) and not hasattr(
        model, "pair_repulsion_fn"
    ):
        raise RuntimeError("MACE_Nonlinear pair repulsion is missing its basis module.")

    if atomic_numbers is not None and len(atomic_numbers) > 0:
        raise ValueError(
            "MACE_Nonlinear extraction always serializes the complete checkpoint "
            "species domain; atomic_numbers subsets are unsupported."
        )
    model_atomic_numbers = [int(value) for value in model.atomic_numbers.tolist()]
    atomic_numbers = list(model_atomic_numbers)
    model_indices = list(range(len(model_atomic_numbers)))

    radial = model.radial_embedding
    if type(radial.bessel_fn).__name__ != "BesselBasis":
        raise RuntimeError(
            "Native nonlinear-MACE extraction currently requires BesselBasis."
        )
    if type(radial.cutoff_fn).__name__ != "PolynomialCutoff":
        raise RuntimeError(
            "Native nonlinear-MACE extraction currently requires PolynomialCutoff."
        )

    distance_transform = {"type": "none"}
    if getattr(radial, "distance_transform", None) is not None:
        transform = radial.distance_transform
        if type(transform).__name__ != "AgnesiTransform":
            raise RuntimeError(
                "Native nonlinear-MACE extraction currently requires AgnesiTransform or no transform."
            )
        distance_transform = {
            "type": "agnesi",
            "a": float(transform.a),
            "q": float(transform.q),
            "p": float(transform.p),
            "covalent_radii": [
                float(value) for value in transform.covalent_radii.numpy(force=True)
            ],
        }

    from mace.modules.blocks import (
        LinearReadoutBlock,
        NonLinearBiasReadoutBlock,
        NonLinearReadoutBlock,
    )

    nonlinear_readout_classes = (NonLinearReadoutBlock, NonLinearBiasReadoutBlock)
    for readout in model.readouts:
        if type(readout) not in (LinearReadoutBlock,) + nonlinear_readout_classes:
            raise RuntimeError(
                "Native nonlinear-MACE extraction only supports LinearReadoutBlock, "
                "NonLinearReadoutBlock, and NonLinearBiasReadoutBlock; found "
                f"{type(readout).__name__}."
            )
        if isinstance(readout, nonlinear_readout_classes) and not all(
            activation.f is torch.nn.functional.silu
            for activation in readout.non_linearity.acts
        ):
            raise RuntimeError(
                "Native nonlinear-MACE extraction requires SiLU nonlinear readouts."
            )

    output = {
        # Format 4 for every export; the nonlinear schema is unchanged from
        # format 3 (linear_up stays a native layer, no inverse).
        "symmetrix_format_version": 4,
        "model_type": "MACE_Nonlinear",
        "head": model.heads[0]
        if hasattr(model, "heads") and len(model.heads) == 1
        else None,
        "atomic_numbers": atomic_numbers,
        "model_atomic_numbers": model_atomic_numbers,
        "model_indices": model_indices,
        "num_elements": len(atomic_numbers),
        "r_cut": float(model.r_max),
        "l_max": int(model.spherical_harmonics._lmax),
        "num_interactions": len(model.interactions),
        "atomic_energies": _tensor(model.atomic_energies_fn.atomic_energies),
        "scale_shift": {
            "scale": _tensor(model.scale_shift.scale),
            "shift": _tensor(model.scale_shift.shift),
        },
        "node_embedding": _linear(model.node_embedding.linear),
        "radial_embedding": {
            "apply_cutoff": bool(getattr(radial, "apply_cutoff", True)),
            "basis": {
                "type": "bessel",
                "weights": _tensor(radial.bessel_fn.bessel_weights),
                "prefactor": float(radial.bessel_fn.prefactor),
            },
            "cutoff": {
                "type": "polynomial",
                "r_max": float(radial.cutoff_fn.r_max),
                "p": int(radial.cutoff_fn.p),
            },
            "distance_transform": distance_transform,
        },
        "interactions": [
            _interaction(interaction) for interaction in model.interactions
        ],
        "products": [_product(product) for product in model.products],
        "readouts": [_readout(readout) for readout in model.readouts],
        "has_zbl": bool(getattr(model, "pair_repulsion", False)),
    }
    if num_spline_points is not None:
        output["radial_embedding"]["num_spline_points"] = int(num_spline_points)
    execution_contract = maybe_make_execution_mh1_contract(output)
    if execution_contract is not None:
        output["execution_contracts"] = {MH1_CONTRACT_KEY: execution_contract}
    if output["has_zbl"]:
        zbl = model.pair_repulsion_fn
        output["zbl"] = {
            "a_exp": float(zbl.a_exp),
            "a_prefactor": float(zbl.a_prefactor),
            "c": _tensor(zbl.c),
            "covalent_radii": _tensor(zbl.covalent_radii),
            "p": _tensor(zbl.p),
        }
    # The MH0 expander is not built for the compressed MH1 schema, so the
    # native monomial stage cannot be recovered from ``products[*]
    # .symmetric_contractions`` after export. Attach the upstream tables here,
    # in upstream order, while the contraction modules are still available.
    output["native_tree_stage"] = _native_tree_stage(model, model_indices, output)
    return output
