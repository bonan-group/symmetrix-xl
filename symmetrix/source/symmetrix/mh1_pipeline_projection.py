"""MH1 staged-chain boundary projection (M3 Task 5).

The whole-module oracle retains its per-layer forward state in the monolith's
own execution vocabulary, and the staged chain has to compose its stage
artifacts against that state. Three facts of the oracle's generic streamed
pair-spline execution define the projection (root-caused 2026-11-18; M3
ledger Rulings 46-48):

1. **Layout.** The monolith's tensor-product execution keeps node blocks in
   mul-ir order (``block.offset + channel * width + component``) while every
   MH1 stage artifact consumes and produces ir_mul node blocks
   (``block.offset + component * multiplicity + channel``) — the generated
   v4 vocabulary. The monolith itself converts at the generated-path boundary
   (``execution_input_1_mul_to_ir`` / ``execution_output_mul_to_ir`` /
   ``execution_output_mask_ir_mul``); the staged chain applies the same
   permutation at its boundary, built from the projected contract's own
   irreps blocks (one source of truth, no second native table).

2. **Streamed block partition.** The oracle accumulates ``messages`` and
   ``densities`` per ``streamed_edge_block_size`` edge block (1024 on host,
   16384 on device): per block it sums each receiver's edges of that block in
   edge order and adds the block sums into the accumulators in block order.
   A receiver-owned stage artifact launched once over the whole graph would
   sum each receiver's edges in one flat run — a different association. The
   chain therefore launches the producer once per block over a block-local
   receiver CSR and adds the scratch outputs into the accumulators, exactly
   reproducing the oracle's association.

3. **Compacted spline species.** The pair-spline tables are indexed by the
   compacted in-graph species (``mh1_spline_global_types``), not by the
   graph's global type ids. The walk maps node and neighbor types through the
   fixture tables' ``global_types`` before forming pair indices.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

#: Identity of the staged raw-tree product payload (tree-contract Task 1).
MH1_PRODUCT_TREE_SCHEMA = "symmetrix.mh1-product-tree/1"
MH1_PRODUCT_TREE_VERSION = 1

#: The product/basis lists are consumed in upstream ``Tables`` order, never
#: destination-sorted. The MH0 validator preserves the order supplied and
#: requires the destination slots to be non-decreasing; upstream's plan is.
MH1_PRODUCT_TREE_PLAN_ORDER = "upstream-tables-v1"

#: Identity of the native tree stage the MH1 export attaches to the model
#: JSON. The block carries the upstream ``B``/``M`` tables verbatim (never a
#: composed-polynomial fold); versioning it lets the projection refuse a
#: payload shape it does not understand instead of reading fields by name.
#:
#: Version 2 binds each stage to the model/head that produced it and to its
#: own arrays (``source_digest``/``arrays_digest``) and adds checked metadata
#: (numbers, components, channels, species policy). Version 1 blocks lack
#: those fields and are refused rather than trusted.
MH1_NATIVE_TREE_STAGE_SCHEMA = "symmetrix.mh1-native-tree/2"
MH1_NATIVE_TREE_STAGE_VERSION = 2
MH1_NATIVE_TREE_STAGE_CARRIER = "upstream-tables-v1"

#: Domain separators for the two stage digests. Both hashes use canonical JSON
#: (sorted keys, fixed separators), so they are independent of whitespace/key
#: order and of how the model file was written.
MH1_NATIVE_TREE_SOURCE_SCHEMA = "symmetrix.mh1-native-tree-source/1"
MH1_NATIVE_TREE_ARRAYS_SCHEMA = "symmetrix.mh1-native-tree-arrays/1"

#: The upstream compile-time plan (``Tables<1>`` for layer 0, ``Tables<0>``
#: for layer 1), extracted in tree-contract Task 0. Only the per-species
#: monomial weights are model data; this file is structural constants.
MH1_PRODUCT_TREE_PLAN_PATH = Path(__file__).with_name("mh1_product_tree_tables.json")

_TREE_PLANS: dict | None = None


def mul_to_ir_mapping(blocks: Sequence[Mapping[str, int]]) -> np.ndarray:
    """The monolith's ``make_mul_to_ir`` for one irreps block list.

    ``blocks`` are the projected contract's block dicts (``offset``,
    ``multiplicity``, ``components``). The result maps a mul-ir slot index to
    the same value's ir_mul slot index: ``mapping[mul_ir] = ir_mul``.
    """

    dimension = max(
        int(block["offset"]) + int(block["multiplicity"]) * int(block["components"])
        for block in blocks
    )
    mapping = np.zeros(dimension, dtype=np.int64)
    for block in blocks:
        offset = int(block["offset"])
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        for channel in range(multiplicity):
            for component in range(width):
                mapping[offset + channel * width + component] = (
                    offset + component * multiplicity + channel
                )
    return mapping


def interaction_layouts(interaction: Mapping[str, object]) -> dict[str, object]:
    """The boundary permutations and block lists one projected interaction needs.

    The projected contract's paths carry every block of the convolution's
    ``input_1`` and ``output`` irreps (the tied UVU paths cover the whole
    dimensions), so the permutations are built from the same payload the
    renderers consumed — one projection, no second block table. The
    ``*_blocks`` lists place the staged l-major ``up`` and ``messages``.
    """

    paths = interaction["paths"]  # type: ignore[index]
    input_1_blocks: dict[int, tuple[int, int]] = {}
    output_blocks: dict[int, tuple[int, int]] = {}
    for path in paths:  # type: ignore[union-attr]
        for name, blocks in (("input_1", input_1_blocks), ("output", output_blocks)):
            block = path[name]  # type: ignore[index]
            blocks[int(block["offset"])] = (
                int(block["multiplicity"]),
                int(block["components"]),
            )
    as_block_dicts = lambda blocks: [  # noqa: E731
        {"offset": offset, "multiplicity": m, "components": w}
        for offset, (m, w) in sorted(blocks.items())
    ]
    input_1 = as_block_dicts(input_1_blocks)
    output = as_block_dicts(output_blocks)
    return {
        "input_1": mul_to_ir_mapping(input_1),
        "output": mul_to_ir_mapping(output),
        "input_1_blocks": input_1,
        "output_blocks": output,
    }


def to_ir_mul(mul_ir_rows: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Project mul-ir node rows (``rows[node * dim + slot]``) to ir_mul.

    ``mapping`` is the monolith's ``make_mul_to_ir`` (``mapping[mul] = ir``):
    the ir_mul row slot ``mapping[s_mul]`` receives the mul-ir slot ``s_mul``.
    """

    rows = np.asarray(mul_ir_rows, dtype=np.float32)
    out = np.empty_like(rows)
    out[..., mapping] = rows
    return out


def to_mul_ir(ir_mul_rows: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Project ir_mul node rows back to the oracle's mul-ir slot order.

    ``mapping`` is the monolith's ``make_mul_to_ir`` (``mapping[mul] = ir``);
    the mul-ir row slot ``s_mul`` holds the ir_mul row slot ``mapping[s_mul]``.
    """

    rows = np.asarray(ir_mul_rows, dtype=np.float32)
    return rows[..., mapping].astype(np.float32, copy=False)


def lmajor_block_slots(
    blocks: Sequence[Mapping[str, int]],
) -> list[tuple[int, int, int]]:
    """Each block's ``(prefix, level_width, within)`` in the l-major layout.

    Every staged node tensor stores element ``(node, m, channel)`` of a block
    at ``N*prefix + (node*(2l+1) + m)*level_width + within + channel``.
    Consecutive same-l blocks share one level (ascending l), exactly the h
    stage's ``mh1_node_program_lmajor_levels`` grouping.
    """

    slots: list[tuple[int, int, int]] = []
    levels: list[list[int]] = []
    level_l = -1
    expected = 0
    for index, block in enumerate(blocks):
        offset = int(block["offset"])
        multiplicity = int(block["multiplicity"])
        components = int(block["components"])
        if offset != expected or components % 2 != 1:
            raise ValueError(
                "l-major blocks must tile the tensor with odd component extents"
            )
        l_value = (components - 1) // 2
        if not levels or l_value != level_l:
            if levels and l_value < level_l:
                raise ValueError("l-major blocks must ascend in l")
            levels.append([])
            level_l = l_value
            slots.append((offset, 0, 0))
        else:
            previous = slots[-1]
            previous_multiplicity = int(blocks[index - 1]["multiplicity"])
            slots.append((previous[0], 0, previous[2] + previous_multiplicity))
        levels[-1].append(index)
        expected += multiplicity * components
    for members in levels:
        last = members[-1]
        width = slots[last][2] + int(blocks[last]["multiplicity"])
        for member in members:
            slots[member] = (slots[member][0], width, slots[member][2])
    return slots


def lmajor_index(blocks: Sequence[Mapping[str, int]], num_nodes: int) -> np.ndarray:
    """``(num_nodes, dimension)`` l-major positions of node-major ir_mul rows.

    Row element ``offset + m*multiplicity + channel`` of node ``n`` lives at
    ``index[n, offset + m*multiplicity + channel]`` of the l-major tensor.
    """

    dimension = sum(
        int(block["multiplicity"]) * int(block["components"]) for block in blocks
    )
    nodes = np.arange(num_nodes, dtype=np.int64)[:, None]
    index = np.empty((num_nodes, dimension), dtype=np.int64)
    for block, (prefix, width, within) in zip(
        blocks, lmajor_block_slots(blocks), strict=True
    ):
        offset = int(block["offset"])
        multiplicity = int(block["multiplicity"])
        components = int(block["components"])
        for m in range(components):
            column = offset + m * multiplicity
            index[:, column : column + multiplicity] = (
                num_nodes * prefix
                + (nodes * components + m) * width
                + within
                + np.arange(multiplicity, dtype=np.int64)[None, :]
            )
    return index


def to_lmajor(rows: np.ndarray, blocks: Sequence[Mapping[str, int]]) -> np.ndarray:
    """The flat l-major tensor of ``(num_nodes, dimension)`` ir_mul rows."""

    rows = np.asarray(rows)
    num_nodes = rows.shape[0]
    flat = np.empty(rows.size, dtype=rows.dtype)
    flat[lmajor_index(blocks, num_nodes).ravel()] = rows.reshape(-1)
    return flat


def from_lmajor(
    values: np.ndarray, blocks: Sequence[Mapping[str, int]], num_nodes: int
) -> np.ndarray:
    """``(num_nodes, dimension)`` ir_mul rows of a flat l-major tensor."""

    return np.asarray(values).reshape(-1)[lmajor_index(blocks, num_nodes)]


_SPLINE_TYPE_TABLES: dict[tuple[int, ...], np.ndarray] = {}


def spline_type_table(global_types: Sequence[int]) -> np.ndarray:
    """The global-id -> compact-id lookup table, cached per vocabulary.

    The table depends on the model's pair-spline vocabulary alone, so the
    per-evaluation walk (M4 Task 8) reads it from this cache instead of
    rebuilding the Python mapping on every evaluation. The table is never
    mutated by a caller: ``compact_spline_types`` only indexes it.
    """

    key = tuple(int(value) for value in global_types)
    table = _SPLINE_TYPE_TABLES.get(key)
    if table is None:
        compact_of = {global_type: index for index, global_type in enumerate(key)}
        # The lookup table is indexed by the GLOBAL type id (the native
        # ``mh1_spline_global_to_active_`` mapping), not by the position in
        # the sorted vocabulary: a graph whose species omit global id 0 (an
        # all-silicon system on a [H, Si] model) indexes the table with the
        # global id itself.
        if compact_of:
            table = np.zeros(max(compact_of) + 1, dtype=np.int32)
            for global_type, compact in compact_of.items():
                table[global_type] = compact
        else:
            table = np.array([], dtype=np.int32)
        table.setflags(write=False)
        _SPLINE_TYPE_TABLES[key] = table
    return table


def compact_spline_types(
    global_types: Sequence[int], node_types: np.ndarray, neigh_types: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map global graph species ids to the pair-spline tables' compact ids."""

    table = spline_type_table(global_types)
    species = np.unique(
        np.concatenate(
            (
                np.asarray(node_types, dtype=np.int64).ravel(),
                np.asarray(neigh_types, dtype=np.int64).ravel(),
            )
        )
    )
    unknown = set(species.tolist()) - set(int(g) for g in global_types)
    if unknown:
        raise ValueError(
            "graph species "
            f"{sorted(unknown)} are absent from the pair-spline tables' "
            f"global_types {list(global_types)}"
        )
    return table[node_types], table[neigh_types]


def type_segmentation(
    num_neigh: np.ndarray, edge_species: np.ndarray, type_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(receiver, species) ranges and the type-sorted edge stream.

    Mirrors the compact graph's additive segmentation
    (``compact_mh1_pipeline_graph``'s type pass): ``offsets``/``counts`` are
    ``nodes*(type_count+1)`` int32 in receiver-major, species-minor order with
    a zero terminal species slot per receiver, and ``edges`` names each
    type-sorted slot's edge (edge-local index), ascending inside one range.
    The terminal slot is zero for a validated vocabulary, so a receiver's
    terminal offset equals its compact end offset.
    """

    counts = np.asarray(num_neigh, dtype=np.int64)
    species = np.asarray(edge_species, dtype=np.int64)
    if species.size and (int(species.min()) < 0 or int(species.max()) >= type_count):
        raise ValueError(
            "edge species must be pair-spline vocabulary indices in "
            f"[0, {type_count}); got [{int(species.min())}, "
            f"{int(species.max())}]"
        )
    num_nodes = counts.size
    stride = type_count + 1
    if int(counts.sum()) != species.size:
        raise ValueError(
            f"receiver CSR holds {int(counts.sum())} edges but {species.size} "
            "edge species were supplied"
        )
    receivers = np.repeat(np.arange(num_nodes, dtype=np.int64), counts)
    keys = receivers * stride + species
    order = np.argsort(keys, kind="stable")
    slot_counts = np.bincount(keys, minlength=num_nodes * stride).reshape(
        num_nodes, stride
    )
    counts32 = slot_counts.astype(np.int32)
    flat = counts32.reshape(-1).astype(np.int64)
    offsets = (np.cumsum(flat) - flat).astype(np.int32).reshape(num_nodes, stride)
    return offsets, counts32, order.astype(np.int32)


def receiver_blocks(
    num_neigh: np.ndarray, block_size: int
) -> Iterator[dict[str, np.ndarray]]:
    """Yield the oracle's streamed edge blocks as block-local receiver CSRs.

    The caller's edges are the receiver CSR (``first_neigh`` = exclusive
    cumsum of ``num_neigh``); each block keeps every receiver's edges of that
    block contiguous and in edge order, which is exactly the sub-CSR the
    oracle's per-block gather walks.
    """

    counts = np.asarray(num_neigh, dtype=np.int64)
    offsets = np.zeros(counts.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    num_edges = int(offsets[-1])
    first = 0
    while first < num_edges:
        last = min(first + int(block_size), num_edges)
        local_counts = np.clip(
            np.minimum(offsets[1:], last) - np.maximum(offsets[:-1], first),
            0,
            None,
        )
        local_first = np.minimum(np.maximum(offsets[:-1], first), last) - first
        edge_indices = np.arange(first, last, dtype=np.int64)
        yield {
            "num_neigh": local_counts.astype(np.int32),
            "first_neigh": np.concatenate(
                (local_first, [local_first[-1] + local_counts[-1]])
            ).astype(np.int32),
            "edge_indices": edge_indices,
            "num_edges": edge_indices.size,
        }
        first = last


def upstream_tree_plans() -> dict[tuple, dict[str, object]]:
    """The upstream compile-time tree plan, keyed by the irrep block lists.

    ``Tables<1>`` (layer 0, outputs ``l = 0, 1``) and ``Tables<0>`` (layer 1,
    output ``l = 0``) depend only on the input/output ``l``/parity sequence, so
    every model of the qualified shape shares them and only the weights are
    model data. The packaged file is the Task 0 extraction; it is loaded once
    and never mutated.
    """

    global _TREE_PLANS
    if _TREE_PLANS is None:
        payload = json.loads(MH1_PRODUCT_TREE_PLAN_PATH.read_text())
        if (
            payload.get("identity") != MH1_PRODUCT_TREE_SCHEMA
            or payload.get("version") != MH1_PRODUCT_TREE_VERSION
            or payload.get("plan_order") != MH1_PRODUCT_TREE_PLAN_ORDER
        ):
            raise ValueError(
                "the packaged MH1 product-tree plan identity does not match "
                f"{MH1_PRODUCT_TREE_SCHEMA} version {MH1_PRODUCT_TREE_VERSION} "
                f"in {MH1_PRODUCT_TREE_PLAN_ORDER!r} order"
            )
        plans: dict[tuple, dict[str, object]] = {}
        for stage in payload["stages"].values():
            input_blocks = tuple(
                (int(level), str(parity)) for level, parity in stage["input_blocks"]
            )
            output_blocks = tuple(
                (int(level), str(parity)) for level, parity in stage["output_blocks"]
            )
            key = (input_blocks, output_blocks)
            if key in plans:
                raise ValueError(f"duplicate MH1 product-tree plan {key!r}")
            plans[key] = {
                "num_b": int(stage["num_b"]),
                "num_m": int(stage["num_m"]),
                "num_values": int(stage["num_values"]),
                "products": tuple(
                    (int(destination), int(left), int(right))
                    for destination, left, right in stage["products"]
                ),
                "coefficients": tuple(float(value) for value in stage["coefficients"]),
                "basis": tuple(
                    (int(output_start), int(value_start), int(width))
                    for output_start, value_start, width in stage["basis"]
                ),
            }
        _TREE_PLANS = plans
    return _TREE_PLANS


def _native_product_plan(stage, symmetric):
    """The declared native stage's own B/M plan, for a topology outside the
    qualified upstream file. The product order and coefficients are the
    stage's (already bound by its arrays digest); the same structural checks
    apply, so the emitted body is the same register tree.
    """

    from .mh1_pipeline_topology import _irreps_blocks

    input_blocks = _irreps_blocks(
        symmetric.get("irreps_in"), "products.symmetric_contractions.irreps_in"
    )
    output_blocks = _irreps_blocks(
        symmetric.get("irreps_out"), "products.symmetric_contractions.irreps_out"
    )
    products = [list(int(value) for value in row) for row in stage["products"]]
    coefficients = [float(np.float32(value)) for value in stage["coefficients"]]
    basis = [list(int(value) for value in row) for row in stage["basis"]]
    num_b = int(stage["num_b"])
    num_m = int(stage["num_m"])
    num_values = int(stage["num_values"])
    input_components = int(stage["input_components"])
    output_components = int(stage["output_components"])
    if len(products) != num_b or len(coefficients) != num_b or len(basis) != num_m:
        raise ValueError("the native tree stage extents do not match its arrays")
    produced = [False] * num_values
    for index in range(input_components):
        if index >= num_values:
            raise ValueError("the native tree stage input exceeds num_values")
        produced[index] = True
    for destination, left, right in products:
        if (
            destination < input_components
            or destination >= num_values
            or left < 0
            or left >= destination
            or right < 0
            or right >= destination
        ):
            raise ValueError("the native tree products are not in topological order")
        produced[destination] = True
    if not all(produced):
        raise ValueError("the native tree has an unreachable value slot")
    written = [False] * output_components
    for output_start, value_start, width in basis:
        if (
            output_start < 0
            or value_start < 0
            or width <= 0
            or output_start + width > output_components
            or value_start + width > num_values
        ):
            raise ValueError("the native tree basis exceeds its declared extents")
        for offset in range(width):
            written[output_start + offset] = True
    if not all(written):
        raise ValueError("the native tree basis leaves an output component unwritten")
    return (
        {
            "num_b": num_b,
            "num_m": num_m,
            "num_values": num_values,
            "products": products,
            "coefficients": coefficients,
            "basis": basis,
        },
        input_blocks,
        output_blocks,
    )


def _product_tree_plan(symmetric: Mapping[str, object]):
    from .mh1_pipeline_topology import _irreps_blocks

    input_blocks = _irreps_blocks(
        symmetric.get("irreps_in"), "products.symmetric_contractions.irreps_in"
    )
    output_blocks = _irreps_blocks(
        symmetric.get("irreps_out"), "products.symmetric_contractions.irreps_out"
    )
    key = (
        tuple((level, parity) for _, level, parity in input_blocks),
        tuple((level, parity) for _, level, parity in output_blocks),
    )
    plan = upstream_tree_plans().get(key)
    if plan is None:
        raise ValueError(
            "the model's symmetric-contraction irreps are outside the "
            f"qualified upstream tree plan ({input_blocks} -> {output_blocks}); "
            "the plan is defined for inputs l = 0..3 and outputs l = 0,1 or l = 0"
        )
    return plan, input_blocks, output_blocks


def qualified_tree_plan(symmetric: Mapping[str, object]):
    """The upstream plan for this contraction signature, or ``None``.

    The export-time gate uses this to check a stage against the plan only when
    the model's topology is one the plan qualifies; an unqualified topology
    still exports its native tables and fails closed at projection time.
    """

    try:
        plan, _, _ = _product_tree_plan(symmetric)
    except ValueError:
        return None
    return plan


def _canonical_sha256(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def native_tree_source_digest(model_data: Mapping[str, object], layer: int) -> str:
    """Canonical digest of the head and contraction source for one layer.

    The digest covers the model head, the exported species order, and the
    serialized ``symmetric_contractions`` (the tensors the native weights were
    derived from). A block copied from a different model or head therefore
    has a stale digest even when its products happen to fit the plan.
    """

    try:
        symmetric = model_data["products"][int(layer)]["symmetric_contractions"]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(
            f"products[{int(layer)}].symmetric_contractions is required for the "
            "native tree stage source digest"
        ) from error
    atomic_numbers = model_data.get("model_atomic_numbers")
    if atomic_numbers is None:
        atomic_numbers = model_data.get("atomic_numbers") or ()
    return _canonical_sha256(
        {
            "schema": MH1_NATIVE_TREE_SOURCE_SCHEMA,
            "head": model_data.get("head"),
            "model_atomic_numbers": [int(value) for value in atomic_numbers],
            "symmetric_contractions": symmetric,
        }
    )


def native_tree_arrays_digest(stage: Mapping[str, object]) -> str:
    """Canonical digest of a stage's products/coefficients/basis/weights."""

    return _canonical_sha256(
        {
            "schema": MH1_NATIVE_TREE_ARRAYS_SCHEMA,
            "products": [list(row) for row in stage["products"]],
            "coefficients": [float(value) for value in stage["coefficients"]],
            "basis": [list(row) for row in stage["basis"]],
            "weights": stage["weights"],
        }
    )


_DECLARED_STAGE_KEYS = (
    "num_b",
    "num_m",
    "num_values",
    "channels",
    "input_components",
    "output_components",
    "input_irreps",
    "output_irreps",
    "products",
    "coefficients",
    "basis",
    "weights",
    "source_digest",
    "arrays_digest",
)


def _stage_positive_int(stage: Mapping[str, object], key: str, layer: int) -> int:
    value = stage[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"native_tree_stage.stages.M{layer}.{key} must be a positive integer"
        )
    return value


def _validate_declared_stage(
    model_data: Mapping[str, object], layer: int, stage: Mapping[str, object]
) -> None:
    """Consistency, irreps, and digest checks for one declared stage."""

    missing = [key for key in _DECLARED_STAGE_KEYS if key not in stage]
    if missing:
        raise ValueError(
            f"native_tree_stage.stages.M{layer} is missing {', '.join(missing)}"
        )
    num_b = _stage_positive_int(stage, "num_b", layer)
    num_m = _stage_positive_int(stage, "num_m", layer)
    _stage_positive_int(stage, "num_values", layer)
    channels = _stage_positive_int(stage, "channels", layer)
    _stage_positive_int(stage, "input_components", layer)
    _stage_positive_int(stage, "output_components", layer)

    products = stage["products"]
    coefficients = stage["coefficients"]
    basis = stage["basis"]
    if not isinstance(products, list) or not isinstance(coefficients, list):
        raise ValueError(
            f"native_tree_stage.stages.M{layer}.products/coefficients must be lists"
        )
    if len(products) != num_b or len(coefficients) != num_b:
        raise ValueError(
            f"native_tree_stage.stages.M{layer}.num_b does not match its arrays"
        )
    if not isinstance(basis, list) or len(basis) != num_m:
        raise ValueError(
            f"native_tree_stage.stages.M{layer}.num_m does not match its basis"
        )
    weights = stage["weights"]
    if (
        not isinstance(weights, list)
        or not weights
        or any(not isinstance(row, list) or len(row) != num_m for row in weights)
        or any(
            not isinstance(value, list) or len(value) != channels
            for row in weights
            for value in row
        )
    ):
        raise ValueError(
            f"native_tree_stage.stages.M{layer}.weights must be "
            f"[species][{num_m}][{channels}]"
        )

    try:
        symmetric = model_data["products"][int(layer)]["symmetric_contractions"]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(
            f"products[{int(layer)}].symmetric_contractions is required for the "
            "native tree stage"
        ) from error
    if stage["input_irreps"] != symmetric.get("irreps_in") or stage[
        "output_irreps"
    ] != symmetric.get("irreps_out"):
        raise ValueError(
            f"native_tree_stage.stages.M{layer} irreps do not match "
            f"products[{int(layer)}].symmetric_contractions"
        )
    if stage["source_digest"] != native_tree_source_digest(model_data, layer):
        raise ValueError(
            f"native_tree_stage.stages.M{layer} is stale: its source digest does "
            "not match this model's head and contraction source"
        )
    if stage["arrays_digest"] != native_tree_arrays_digest(stage):
        raise ValueError(
            f"native_tree_stage.stages.M{layer} arrays do not match their digest"
        )


def _validate_declared_metadata(
    stage: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    channels: int,
    input_components: int,
    output_components: int,
    species: int,
    species_agnostic: object,
    layer: int,
) -> None:
    """Plan- and model-dependent metadata checks for one declared stage."""

    expected = {
        "num_b": int(plan["num_b"]),
        "num_m": int(plan["num_m"]),
        "num_values": int(plan["num_values"]),
        "channels": channels,
        "input_components": input_components,
        "output_components": output_components,
    }
    for key, value in expected.items():
        if stage[key] != value:
            raise ValueError(
                f"native_tree_stage.stages.M{layer}.{key} is {stage[key]!r}, "
                f"expected {value!r}"
            )
    if not isinstance(species_agnostic, bool):
        raise ValueError("native_tree_stage.species_agnostic must be a boolean")
    rows = len(stage["weights"])
    if species_agnostic:
        if rows != 1:
            raise ValueError(
                f"native_tree_stage.stages.M{layer} declares an agnostic product "
                f"but carries {rows} species rows"
            )
    elif rows != species:
        raise ValueError(
            f"native_tree_stage.stages.M{layer} is species-dependent but carries "
            f"{rows} rows for {species} species"
        )


def _native_stage(model_data: Mapping[str, object], layer: int) -> Mapping[str, object]:
    """Return one layer's native tree stage, or refuse.

    Three native carriers are accepted; none is re-solved:

    - the versioned ``native_tree_stage`` block the MH1 export attaches to the
      model JSON (``symmetrix.mh1-native-tree/2``), whose stages carry the
      upstream ``B``/``M`` tables verbatim and are bound to the model/head by
      ``source_digest`` and to their arrays by ``arrays_digest``;
    - the repo exporter's ``foundation_pipeline.stages.M0/M1`` payload, whose
      products are destination-sorted by ``_symmetric_contraction`` and are
      re-ordered here;
    - the upstream v0.3.0 export tables ``B{layer}_spec`` /
      ``B{layer}_coefficients`` / ``M{layer}_spec`` / ``M{layer}_weights``,
      already in upstream ``Tables`` order.

    The former contraction-tensor fold is not a fallback: it targets the
    composed polynomial rather than the exporter's native weight transform, so
    it cannot reproduce the upstream weights bitwise.
    """

    name = f"M{int(layer)}"
    declaration = model_data.get("native_tree_stage")
    if declaration is not None:
        if not isinstance(declaration, Mapping):
            raise ValueError("native_tree_stage must be an object")
        if (
            declaration.get("schema") != MH1_NATIVE_TREE_STAGE_SCHEMA
            or declaration.get("version") != MH1_NATIVE_TREE_STAGE_VERSION
            or declaration.get("plan_order") != MH1_PRODUCT_TREE_PLAN_ORDER
            or declaration.get("carrier") != MH1_NATIVE_TREE_STAGE_CARRIER
        ):
            raise ValueError(
                "the MH1 native tree stage does not match "
                f"{MH1_NATIVE_TREE_STAGE_SCHEMA} version "
                f"{MH1_NATIVE_TREE_STAGE_VERSION} in "
                f"{MH1_PRODUCT_TREE_PLAN_ORDER!r} order"
            )
        if not isinstance(declaration.get("species_agnostic"), bool):
            raise ValueError("native_tree_stage.species_agnostic must be a boolean")
        stages = declaration.get("stages")
        if not isinstance(stages, Mapping) or not isinstance(stages.get(name), Mapping):
            raise ValueError(f"native_tree_stage.stages.{name} is required")
        stage = stages[name]
        _validate_declared_stage(model_data, layer, stage)
        return {**stage, "species_agnostic": declaration["species_agnostic"]}

    foundation = model_data.get("foundation_pipeline")
    stages = foundation.get("stages") if isinstance(foundation, Mapping) else None
    if isinstance(stages, Mapping) and isinstance(stages.get(name), Mapping):
        stage = stages[name]
        return {
            "products": stage["products"],
            "coefficients": stage["coefficients"],
            "basis": stage["basis"],
            "weights": stage["weights"],
        }
    spec = model_data.get(f"B{int(layer)}_spec")
    coefficients = model_data.get(f"B{int(layer)}_coefficients")
    basis = model_data.get(f"M{int(layer)}_spec")
    weights = model_data.get(f"M{int(layer)}_weights")
    if all(value is not None for value in (spec, coefficients, basis, weights)):
        return {
            "products": spec,
            "coefficients": coefficients,
            "basis": basis,
            "weights": weights,
        }
    raise ValueError(
        f"products[{int(layer)}] carries no native tree payload; re-export the "
        "model so it carries the versioned native_tree_stage block, the upstream "
        "B/M tables, or the foundation pipeline stage. The staged tree contract "
        "never re-solves the contraction tensors."
    )


def _ordered_products(
    products: Sequence[Sequence[int]],
    coefficients: Sequence[float],
    plan: Mapping[str, object],
    precision: str,
) -> tuple[list[list[int]], list[float]]:
    """Re-order a native product list into the upstream plan order.

    The product *set* must equal the plan's; only the list order (and the
    coefficients zipped beside it) changes. FP32 emits the plan's float32
    coefficients; FP64 retains the model's native coefficient precision after
    the same plan-compatibility check.
    """

    native: dict[tuple[int, int, int], float] = {}
    for product, coefficient in zip(products, coefficients, strict=True):
        key = tuple(int(value) for value in product)
        if len(key) != 3:
            raise ValueError("native tree products must be [destination, left, right]")
        if key in native:
            raise ValueError(f"native tree product {key} is duplicated")
        native[key] = float(coefficient)
    expected = {tuple(int(value) for value in row) for row in plan["products"]}
    if set(native) != expected:
        missing = sorted(expected - set(native))[:4]
        extra = sorted(set(native) - expected)[:4]
        raise ValueError(
            "the native tree products do not match the upstream plan "
            f"(missing {missing}, unexpected {extra})"
        )
    ordered_products = [list(row) for row in plan["products"]]
    ordered_coefficients = []
    for row, plan_coefficient in zip(
        plan["products"], plan["coefficients"], strict=True
    ):
        key = tuple(int(value) for value in row)
        if np.float32(native[key]) != np.float32(plan_coefficient):
            raise ValueError(
                f"native tree coefficient for {key} differs from the upstream plan"
            )
        ordered_coefficients.append(
            float(native[key])
            if precision == "float64"
            else float(np.float32(plan_coefficient))
        )
    return ordered_products, ordered_coefficients


def _native_weights(
    weights: object,
    species: int,
    num_m: int,
    channels: int,
    dtype: np.dtype,
) -> np.ndarray:
    """The native weights, copied bit-for-bit (only the dtype cast is applied).

    A species axis smaller than the model's is accepted only when every row is
    identical (agnostic products) and is broadcast; a species-dependent source
    with a mismatched axis is refused rather than silently truncated.
    """

    array = np.asarray(weights)
    if array.ndim != 3 or array.shape[1] != num_m or array.shape[2] != channels:
        raise ValueError(
            "native tree weights must be [species][basis][channels] "
            f"({array.shape} != [*, {num_m}, {channels}])"
        )
    if array.shape[0] != species:
        if not np.array_equal(array, np.broadcast_to(array[0], array.shape)):
            raise ValueError(
                "native tree weights are species-dependent but the model's "
                "species axis differs; refusing to broadcast"
            )
        array = np.broadcast_to(array[0], (species, num_m, channels))
    return np.array(array, dtype=dtype, copy=True)


def project_product_tree(
    model_data: Mapping[str, object],
    layer: int,
    *,
    native: Mapping[str, object] | None = None,
    precision: str = "float32",
) -> dict[str, object]:
    """Project one layer's raw tree product payload (MH0 five-array shape).

    The native stage comes from the versioned ``native_tree_stage`` block, the
    repo exporter's ``foundation_pipeline`` stage, or the upstream v0.3.0
    tables (see :func:`_native_stage`); this function only re-orders the
    product list into the upstream ``Tables`` plan order and copies the native
    weights bit-for-bit. A declared stage is checked against its
    ``source_digest``/``arrays_digest`` and against the plan's numbers,
    components, channels, and species policy before any array is used. It
    never re-solves the contraction tensors: the contraction fold targets the
    composed polynomial, whose least-squares solution is not unique at the
    float32-origin floor and is not bitwise to the exporter's native weights.

    ``_symmetric_contraction`` cannot be used verbatim here either: it needs
    the expanded monomial model and returns destination-sorted products, the
    order the Task 0 addendum measured as non-bitwise. ``plan_order`` states
    the upstream order explicitly so the MH0 validator preserves it. This is
    the product payload the node-program renderer consumes; it is not a
    fallback for the folded table.
    """

    if not 0 <= int(layer) < min(3, len(model_data["products"])):
        raise ValueError("staged tree layer is outside the model depth")
    try:
        symmetric = model_data["products"][int(layer)]["symmetric_contractions"]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(
            f"products[{int(layer)}].symmetric_contractions is required for the "
            "staged tree payload"
        ) from error
    if precision not in ("float32", "float64"):
        raise ValueError(
            f"product tree precision must be float32 or float64; got {precision!r}"
        )
    stage = native if native is not None else _native_stage(model_data, layer)
    try:
        plan, input_blocks, output_blocks = _product_tree_plan(symmetric)
    except ValueError:
        # The qualified upstream plan file covers the production MH-1
        # topology. A digest-bound ``native_tree_stage`` block from another
        # topology carries its own B/M plan (the exporter ports the same
        # upstream derivation), so the register tree is defined there too;
        # the fallback is explicit and only applies to a stage whose
        # source/arrays digests ``_native_stage`` has already validated.
        if not (isinstance(stage, Mapping) and "source_digest" in stage):
            raise
        plan, input_blocks, output_blocks = _native_product_plan(stage, symmetric)
    channels = int(input_blocks[0][0])
    if channels <= 0 or any(
        int(multiplicity) != channels for multiplicity, _, _ in input_blocks
    ):
        raise ValueError(
            "the staged tree contract requires uniform input channel multiplicity"
        )
    input_components = sum(2 * level + 1 for _, level, _ in input_blocks)
    output_components = sum(2 * level + 1 for _, level, _ in output_blocks)
    species_source = model_data.get("model_indices")
    if species_source is None:
        species_source = model_data.get("atomic_numbers")
    species = len(species_source or ())
    if species <= 0:
        raise ValueError(
            "the staged tree payload needs the model's exported species rows "
            "(model_indices or atomic_numbers)"
        )
    if isinstance(stage, Mapping) and "source_digest" in stage:
        _validate_declared_metadata(
            stage,
            plan=plan,
            channels=channels,
            input_components=input_components,
            output_components=output_components,
            species=species,
            species_agnostic=stage.get("species_agnostic"),
            layer=int(layer),
        )
    products, coefficients = _ordered_products(
        stage["products"], stage["coefficients"], plan, precision
    )
    if [list(int(value) for value in row) for row in stage["basis"]] != [
        list(row) for row in plan["basis"]
    ]:
        raise ValueError("the native tree basis does not match the upstream plan")
    dtype = np.dtype(np.float32 if precision == "float32" else np.float64)
    weights = _native_weights(
        stage["weights"], species, int(plan["num_m"]), channels, dtype
    )
    payload = {
        "identity": MH1_PRODUCT_TREE_SCHEMA,
        "version": MH1_PRODUCT_TREE_VERSION,
        "layer": int(layer),
        "plan_order": MH1_PRODUCT_TREE_PLAN_ORDER,
        "input_components": input_components,
        "output_components": output_components,
        "num_values": int(plan["num_values"]),
        "num_b": int(plan["num_b"]),
        "num_m": int(plan["num_m"]),
        "channels": channels,
        "products": products,
        "coefficients": coefficients,
        "basis": [list(row) for row in plan["basis"]],
        "weights": weights.tolist(),
        "input_irreps": str(symmetric["irreps_in"]),
        "output_irreps": str(symmetric["irreps_out"]),
    }
    from .foundation_pipeline_contract import validate_product_tree_payload

    validate_product_tree_payload(payload, channels=channels, species_count=species)
    return payload
