"""Export the upstream-style coupled M0/M1 foundation pipeline.

MIT License

The greedy tree selection below is adapted from code distributed under the
upstream project's MIT license:

    Copyright (c) 2024-2025 William C Witt
    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:
    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

The greedy tree selection and exact coefficient transformation are adapted
from the ``symmetric_contraction`` implementation in the upstream Symmetrix
extractor (``symmetrix/source/symmetrix/extract_mace_data.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from inspect import signature
from typing import Any

import numpy as np

from .foundation_pipeline_contract import validate_foundation_pipeline


def _as_float_array(value):
    return np.asarray(
        value.detach().cpu().numpy() if hasattr(value, "detach") else value,
        dtype=np.float64,
    )


def _symmetric_contraction(
    module,
    elements: Sequence[int],
    layer: int,
    expanded_model: Mapping[str, Any],
    use_cueq_cg: bool = False,
    tolerance: float = 1e-6,
):
    """Select a greedy coupled basis and transform model weights into it."""

    import torch
    from e3nn.o3 import Irreps, wigner_3j
    from mace.tools.cg import U_matrix_real

    if "use_cueq_cg" in signature(U_matrix_real).parameters:
        cg_options = {"use_cueq_cg": use_cueq_cg}
    elif use_cueq_cg:
        raise ValueError("This mace-torch version cannot export reduced CG matrices.")
    else:
        cg_options = {}

    irreps_in = [ir for _, ir in module.irreps_in]
    output_irreps = module.irreps_out
    if layer == 1 and expanded_model.get("model_type") == "MACELES":
        # MACELES retains higher irreps for optional multipoles. The
        # admitted scalar charge and energy heads both consume only 0e,
        # matching the expanded M1 polynomial from contraction zero.
        output_irreps = output_irreps[:1]
    irreps_out = [ir for _, ir in output_irreps]
    input_irreps = Irreps([(1, (ir.l, ir.p)) for ir in irreps_in])
    first_species_weights = next(iter(expanded_model[f"M{layer}_weights"].values()))
    model_channels = (
        len(next(iter(first_species_weights.values())))
        if layer == 0
        else len(first_species_weights)
    )
    offsets = np.cumsum([0] + [2 * ir.l + 1 for ir in irreps_in])
    correlation = module.contractions[0].correlation

    nodes = [
        dict(l=ir.l, p=ir.p, depth=1, j=j, parent=None, cg=[], poly=[])
        for j, ir in enumerate(irreps_in)
    ]
    for j, node in enumerate(nodes):
        node["poly"] = [{(int(offsets[j] + m),): 1.0} for m in range(2 * node["l"] + 1)]
    targets = {(ir.l, ir.p) for ir in irreps_out}
    for depth in range(2, correlation + 1):
        for node in [
            candidate for candidate in nodes if candidate["depth"] == depth - 1
        ]:
            for j, ir in enumerate(irreps_in):
                if depth == 2 and j < node["j"]:
                    continue
                for l in range(abs(node["l"] - ir.l), node["l"] + ir.l + 1):
                    parity = node["p"] * ir.p
                    if depth == correlation and (l, parity) not in targets:
                        continue
                    coupling = wigner_3j(
                        node["l"], ir.l, l, dtype=torch.float64
                    ).numpy()
                    cg = [
                        (M, m1, m2, coupling[m1, m2, M])
                        for m1, m2, M in zip(*np.nonzero(np.abs(coupling) > 1e-12))
                    ]
                    poly = [{} for _ in range(2 * l + 1)]
                    for M, m1, m2, coefficient in cg:
                        for monomial, value in node["poly"][m1].items():
                            key = tuple(sorted(monomial + (int(offsets[j] + m2),)))
                            poly[M][key] = (
                                poly[M].get(key, 0.0) + float(coefficient) * value
                            )
                    if any(
                        abs(value) > 1e-12
                        for component in poly
                        for value in component.values()
                    ):
                        nodes.append(
                            dict(
                                l=l,
                                p=parity,
                                depth=depth,
                                j=j,
                                parent=node,
                                cg=cg,
                                poly=poly,
                            )
                        )

    used = set()

    def cost(node):
        if node["parent"] is None or id(node) in used:
            return 0
        return len(node["cg"]) + cost(node["parent"])

    basis = []
    canonical_u_cache = {}
    for output_index, irrep in enumerate(irreps_out):
        for depth in range(1, correlation + 1):
            u_key = (irrep.l, irrep.p, depth)
            if u_key not in canonical_u_cache:
                canonical_u_cache[u_key] = _as_float_array(
                    U_matrix_real(
                        input_irreps,
                        Irreps([(1, (irrep.l, irrep.p))]),
                        depth,
                        normalization="component",
                        **cg_options,
                    )[1]
                )
            U = canonical_u_cache[u_key]
            U = U.reshape(2 * irrep.l + 1, *U.shape[-depth - 1 :])
            if not U.any():
                continue
            pool = [
                node
                for node in nodes
                if node["depth"] == depth
                and (node["l"], node["p"]) == (irrep.l, irrep.p)
            ]
            nonzero = list(zip(*np.nonzero(U)))
            monomials = {
                monomial
                for node in pool
                for component in node["poly"]
                for monomial in component
            }
            monomials |= {tuple(sorted(index[1:-1])) for index in nonzero}
            index = {
                monomial: value for value, monomial in enumerate(sorted(monomials))
            }

            def row(poly):
                result = np.zeros((2 * irrep.l + 1) * len(index))
                for component, values in enumerate(poly):
                    for monomial, value in values.items():
                        result[component * len(index) + index[monomial]] += value
                return result

            q_matrix = np.zeros((0, (2 * irrep.l + 1) * len(index)))
            chosen = []
            chosen_ids = set()
            while True:
                best = None
                for node in pool:
                    if id(node) in chosen_ids:
                        continue
                    vector = row(node["poly"])
                    residual = vector.copy()
                    for _ in range(2):
                        residual -= q_matrix.T @ (q_matrix @ residual)
                    independent = np.linalg.norm(residual) > 1e-8 * np.linalg.norm(
                        vector
                    )
                    if independent and (best is None or cost(node) < best[0]):
                        best = (cost(node), node, residual)
                if best is None:
                    break
                q_matrix = np.vstack([q_matrix, best[2] / np.linalg.norm(best[2])])
                chosen.append(best[1])
                chosen_ids.add(id(best[1]))
                node = best[1]
                while node["parent"] is not None:
                    used.add(id(node))
                    node = node["parent"]
            V = np.zeros((U.shape[-1], (2 * irrep.l + 1) * len(index)))
            for nonzero_index in nonzero:
                V[
                    nonzero_index[-1],
                    nonzero_index[0] * len(index)
                    + index[tuple(sorted(nonzero_index[1:-1]))],
                ] += U[nonzero_index]
            B = np.array([row(node["poly"]) for node in chosen])
            transformed = np.linalg.lstsq(B.T, V.T, rcond=None)[0]
            denominator = float(np.abs(V).max())
            if (
                denominator
                and np.abs(B.T @ transformed - V.T).max() > tolerance * denominator
            ):
                raise ValueError(
                    f"M{layer} coupling trees do not span the model basis "
                    f"(output={output_index}, depth={depth}, residual="
                    f"{np.abs(B.T @ transformed - V.T).max():.3e}, "
                    f"scale={denominator:.3e})"
                )
            for basis_index, node in enumerate(chosen):
                basis.append((output_index, node))

    value_slots = {
        id(node): offsets[j] + np.arange(2 * node["l"] + 1)
        for j, node in enumerate(nodes[: len(irreps_in)])
    }
    value_count = int(offsets[-1])
    products = {}
    for node in nodes:
        if id(node) not in used:
            continue
        value_slots[id(node)] = np.arange(value_count, value_count + 2 * node["l"] + 1)
        value_count += 2 * node["l"] + 1
        for M, m1, m2, coefficient in node["cg"]:
            destination = int(value_slots[id(node)][M])
            left = int(value_slots[id(node["parent"])][m1])
            right = int(offsets[node["j"]] + m2)
            key = (destination, min(left, right), max(left, right))
            products[key] = products.get(key, 0.0) + float(coefficient)

    output_offsets = np.cumsum([0] + [2 * ir.l + 1 for ir in irreps_out])

    if layer == 0:
        expanded_monomials = {
            int(output): [tuple(int(component) for component in term) for term in terms]
            for output, terms in expanded_model["M0_monomials"].items()
        }
        expanded_weights = expanded_model["M0_weights"]
    else:
        expanded_monomials = [
            tuple(int(component) for component in term)
            for term in expanded_model["M1_monomials"]
        ]
        expanded_weights = expanded_model["M1_weights"]

    def mapping_get(value, key):
        if key in value:
            return value[key]
        return value[str(key)]

    weights_by_basis = []
    for output_index, _irrep in enumerate(irreps_out):
        output_basis = [
            (basis_index, node)
            for basis_index, (basis_output, node) in enumerate(basis)
            if basis_output == output_index
        ]
        if not output_basis:
            continue
        output_start = int(output_offsets[output_index])
        output_width = 2 * _irrep.l + 1
        if layer == 0:
            target_terms = [
                expanded_monomials[output_start + offset]
                for offset in range(output_width)
            ]
        else:
            target_terms = [expanded_monomials for _ in range(output_width)]
        monomials = {
            monomial
            for _, node in output_basis
            for component in node["poly"]
            for monomial in component
        }
        monomials.update(monomial for terms in target_terms for monomial in terms)
        index = {monomial: value for value, monomial in enumerate(sorted(monomials))}

        def row(poly):
            result = np.zeros(output_width * len(index), dtype=np.float64)
            for component, values in enumerate(poly):
                for monomial, value in values.items():
                    result[component * len(index) + index[monomial]] += value
            return result

        matrix = np.array([row(node["poly"]) for _, node in output_basis])
        basis_weights = np.zeros(
            (len(elements), len(output_basis), int(model_channels)), dtype=np.float64
        )
        for species_index in range(len(elements)):
            for channel in range(int(model_channels)):
                target = np.zeros(output_width * len(index), dtype=np.float64)
                species_weights = mapping_get(expanded_weights, species_index)
                for offset, terms in enumerate(target_terms):
                    if layer == 0:
                        output_weights = mapping_get(
                            species_weights, output_start + offset
                        )
                        target_values = output_weights[channel]
                    else:
                        target_values = species_weights[channel]
                    for monomial, value in zip(terms, target_values):
                        target[offset * len(index) + index[monomial]] = float(value)
                transformed = np.linalg.lstsq(matrix.T, target, rcond=None)[0]
                residual = np.abs(matrix.T @ transformed - target).max()
                # Checkpoint weights are frequently float32-origin: their
                # rounding (~1e-7 relative) is the floor any exact fit can
                # reach, so gate on float32 accuracy rather than float64.
                denominator = max(float(np.abs(target).max()), 1.0)
                if residual > 1e-7 * denominator:
                    raise ValueError(
                        f"M{layer} canonical coefficients do not span the "
                        f"selected coupling trees (layer={layer}, "
                        f"output={output_index}, species={species_index}, "
                        f"channel={channel}, residual={residual:.3e}, "
                        f"scale={denominator:.3e})"
                    )
                basis_weights[species_index, :, channel] = transformed
        for local_index, (basis_index, _node) in enumerate(output_basis):
            weights_by_basis.append((basis_index, basis_weights[:, local_index, :]))

    weights_by_basis.sort(key=lambda item: item[0])
    basis_payload = []
    for output, node in basis:
        value = value_slots.get(id(node))
        if value is None or len(value) == 0:
            raise ValueError(
                "selected coupling tree is missing an allocated value slot"
            )
        basis_payload.append(
            [int(output_offsets[output]), int(value[0]), 2 * node["l"] + 1]
        )
    weight_payload = np.stack(
        [weights for _, weights in weights_by_basis], axis=1
    ).tolist()
    ordered_products = sorted(products.items())
    return {
        "input_components": int(offsets[-1]),
        "output_components": int(output_offsets[-1]),
        "value_count": int(value_count),
        "products": [list(key) for key, _ in ordered_products],
        "coefficients": [float(value) for _, value in ordered_products],
        "basis": basis_payload,
        "weights": weight_payload,
        "input_irreps": str(module.irreps_in),
        "output_irreps": str(output_irreps),
    }


def export_foundation_pipeline(model, atomic_numbers, expanded_model):
    """Return a validated coupled payload using the canonical float64 U basis."""

    import torch

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        return _export_foundation_pipeline_impl(model, atomic_numbers, expanded_model)
    finally:
        torch.set_default_dtype(previous_dtype)


def _export_foundation_pipeline_impl(model, atomic_numbers, expanded_model):
    """Return a validated coupled payload or ``None`` for unsupported models."""

    interaction_count = len(getattr(model, "interactions", ()))
    if interaction_count == 2:
        if not hasattr(model, "products") or len(model.products) != 2:
            return None
        modules = (
            ("M0", model.products[0].symmetric_contractions, 0),
            ("M1", model.products[1].symmetric_contractions, 1),
        )
    elif interaction_count == 1:
        if (
            not hasattr(model, "products")
            or len(model.products) != 1
            or len(getattr(model, "readout_products", ())) != 1
            or len(getattr(model, "readouts", ())) != 1
        ):
            return None
        modules = (
            ("M0", model.products[0].symmetric_contractions, 0),
            ("M1", model.readout_products[0].symmetric_contractions, 1),
        )
    else:
        return None
    channels = int(model.node_embedding.linear.irreps_out.count("0e"))
    correlation = int(
        model.products[0].symmetric_contractions.contractions[0].correlation
    )
    elements = [
        model.atomic_numbers.tolist().index(int(number)) for number in atomic_numbers
    ]
    stages = {}
    for name, module, layer in modules:
        stage = _symmetric_contraction(
            module,
            elements,
            layer,
            expanded_model,
            use_cueq_cg=bool(getattr(model, "use_reduced_cg", False)),
        )
        stages[name] = stage
    payload = {
        "version": 1,
        "atomic_numbers": [int(number) for number in atomic_numbers],
        "channels": channels,
        "correlation": correlation,
        "stages": stages,
    }
    from .foundation_pipeline_contract import (
        _fingerprint,
        validate_readout_hidden_width,
    )

    for stage in stages.values():
        stage["fingerprint"] = _fingerprint(stage)
    payload["fingerprint"] = _fingerprint(payload)
    # The readout hidden width is model state (readout_2_hidden_size), not
    # payload identity: it rides beside the fingerprint for the native
    # payload gate, which compares it with the model-derived topology.
    payload["readout_hidden"] = validate_readout_hidden_width(
        (expanded_model or {}).get("readout_2_hidden_size", 16)
    )
    return validate_foundation_pipeline(payload, model=expanded_model)
