"""The MH1 bundle path's native composition (M5 Task 6 cutover).

The bundle path's production walk used to be the Python composition
(`mh1_pipeline_walk.walk_forward` / `walk_reverse`) executed once per
calculator evaluation. This module owns the same two phases as ONE native
pair - `execute_mh1_pipeline_forward` then `execute_mh1_pipeline_reverse` -
over one persistent `Mh1PipelineWorkspace`, with the GIL released around each
native region by the pybind bindings:

- the *graph assembly* stays Python (the neighbor list, `num_neigh`, the
  source/receiver lists, the per-edge distances and displacement vectors, and
  the evaluator's own `compute_Y` harmonics): only the graph's own state is
  built per evaluation. On a fully periodic cell the edge enumeration can be
  the extension's Kokkos builder instead of the Python neighbor list (M6
  Task 3); both constructors emit the walk's graph in one canonical order, so
  the carrier sees the same graph either way;
- everything *model-static* is built once, at bundle configuration
  (`walk_workspace_widths`, the `e` interlude's instruction table, the
  layer-1 `linear_up` fold descriptor, the per-layer projection masks, the
  workspace's parameter arenas, and - per species vocabulary - the fitted
  pair-spline tables in their float32 launch form);
- the workspace is sized growth-only: a graph no larger than the previous one
  moves no buffer.

Keepalive contract (R1): every array whose data pointer the native side holds
during a call is a live Python object for that call's duration. The per-call
arrays are bound to locals in `run`, which outlive both native calls; the
model-static arrays are held by this object, and the workspace's own
read-only tables are held by the workspace handle.

The energy tail is native and bit-identical to the walk's (`atomic[node] +
float32(scale) * energy + shift`, T4's gate). The per-evaluation *reductions*
are the chain's own too (M6 Task 2): the reverse composition merges the
directed edge forces onto their atoms in the monolith's event order
(`reduce_node_forces`) and accumulates the virial at the cell volume
(`reduce_stress`), so `run` returns those buffers and the calculator
performs no reduction of the directed buffer. Both are copies: the
workspace's buffers are reused by the next evaluation.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict

import numpy as np

from . import symmetrix

# The model's `e` interlude program: one row per path with the columns
# `execute_mh1_pipeline_forward` reads.
_EMBEDDING_INSTRUCTION_COLUMNS = 6
# The layer-1 `linear_up` transpose descriptor: one row per path with the
# thirteen columns `execute_mh1_pipeline_reverse` reads.
_FOLD_INSTRUCTION_COLUMNS = 13
# The prepared layer-0 table algebra this carrier understands. A cache entry
# never serves a graph prepared under another algebra version.
_MH1_L0_ALGEBRA_VERSION = "m4-l0-v1"
_MH1_L0_CACHE_ENTRIES = 16
_MH1_L0_CACHE_BYTES = 2 * 1024**3


class _Mh1L0Store:
    """The bounded prepared layer-0 entries and their counters.

    One carrier owns one store; a carrier rebuilt over the same evaluator for a
    new neighbour graph is handed the same store, because an entry is keyed by
    the model identity, the sorted species vocabulary, and the precision - not
    by the graph. The workspace binding stays per carrier.
    """

    def __init__(self, *, max_entries, max_bytes):
        self.entries = OrderedDict()
        self.bytes = 0
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self.counters = {
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_evictions": 0,
            "cache_pins": 0,
            "preparations": 0,
            "timed_preparations": 0,
            "timed_workspace_growth_bytes": 0,
        }


class _Mh1SplineStore:
    """Bounded host launch tables retained across cursor rebuilds.

    Each entry owns its coefficients and is independent of a graph/workspace.
    A live cursor retains its current table even when the LRU evicts it.
    """

    def __init__(self, evaluator, preparation):
        self.evaluator_identity = id(evaluator)
        self.preparation = preparation
        self.generation = evaluator.mh1_pipeline_table_generation
        self.entries = OrderedDict()
        self._sizes = {}
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.sync_limits(evaluator)

    def matches(self, evaluator, preparation):
        return (
            self.evaluator_identity == id(evaluator)
            and self.preparation is preparation
            and self.generation == evaluator.mh1_pipeline_table_generation
        )

    def sync_limits(self, evaluator):
        limits = evaluator.radial_table_cache_report()["set"]
        self.set_limits(limits["max_bytes"], limits["max_entries"])

    def set_limits(self, max_bytes, max_entries):
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self._evict_to_limit()

    def _evict_to_limit(self):
        while self.entries and (
            not self.max_entries
            or not self.max_bytes
            or len(self.entries) > self.max_entries
            or self.bytes > self.max_bytes
        ):
            key, _ = self.entries.popitem(last=False)
            self.bytes -= self._sizes.pop(key)
            self.evictions += 1

    def find(self, vocabulary):
        tables = self.entries.get(vocabulary)
        if tables is None:
            self.misses += 1
        else:
            self.hits += 1
            self.entries.move_to_end(vocabulary)
        return tables

    def insert(self, vocabulary, tables):
        # Shared static arrays are charged once per entry. This deliberately
        # bounds retained table storage even if an array is shared by entries.
        arrays = {
            id(array): array
            for layer in tables
            for array in layer.values()
            if isinstance(array, np.ndarray)
        }
        size = sum(array.nbytes for array in arrays.values())
        if not self.max_entries or not self.max_bytes or size > self.max_bytes:
            return
        if vocabulary in self.entries:
            self.entries.pop(vocabulary)
            self.bytes -= self._sizes.pop(vocabulary)
        self.entries[vocabulary] = tables
        self._sizes[vocabulary] = size
        self.bytes += size
        self._evict_to_limit()

    def report(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "entries": len(self.entries),
            "bytes": self.bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
        }


def _int32(values):
    return np.ascontiguousarray(np.asarray(values), dtype=np.int32)


def _float64(values):
    return np.ascontiguousarray(np.asarray(values), dtype=np.float64)


def walk_workspace_widths(preparation):
    """The declared stage widths the walk workspace sizes its packet from.

    One entry per layer, in the order `ensure_mh1_pipeline_workspace` reads
    them; every value comes from the model-static walk preparation (the
    node-program pack and the radial interaction's own extents).
    """

    from .mh1_pipeline_walk import density_path_value_count

    widths = []
    for layer in (0, 1):
        prepared = preparation.layers[layer]
        pack = prepared["pack"]
        widths.append(
            {
                "layer_input": int(pack["linears"]["skip"]["input_dimension"]),
                "messages": int(prepared["messages_extent"]),
                "edge_weights": int(prepared["extents_m"]["weight"]),
                "up": int(pack["linears"]["linear_up"]["output_dimension"]),
                "pre_gate": int(pack["linears"]["linear_res"]["output_dimension"]),
                "interaction_output": int(
                    pack["linears"]["linear_2"]["output_dimension"]
                ),
                "layer_output": int(pack["product"]["output_dimension"]),
                "gated": int(pack["gate"]["output_dimension"]),
                "density_path_values": density_path_value_count(pack),
            }
        )
    return widths


def embedding_interlude_program(model_data, *, precision="float32"):
    """The `e` interlude's instruction table, exactly as the walk runs it.

    The native interlude evaluates this table instead of the E3 linear: the
    host E3 linear coalesces adjacent same-output instructions, which
    reassociates the source sum, and the walk's `e` output is a bit-level
    contract (M5 Task 4's ruling). The scalar tables follow the pipeline
    precision.
    """

    from .mh1_pipeline_walk import (
        _irreps_blocks_with_offsets,
        _mul_to_ir,
        _pipeline_scalar_dtype,
    )

    dtype = _pipeline_scalar_dtype(precision)
    descriptor = model_data["node_embedding"]
    instructions = descriptor["instructions"]
    in_blocks = _irreps_blocks_with_offsets(descriptor["irreps_in"])
    out_blocks = _irreps_blocks_with_offsets(descriptor["irreps_out"])
    weight = np.asarray(descriptor["weight"]["values"], dtype=dtype)
    mask_mul = np.asarray(descriptor["output_mask"]["values"], dtype=dtype)
    mapping = _mul_to_ir(descriptor["irreps_out"])
    mask_ir = np.empty_like(mask_mul)
    mask_ir[mapping] = mask_mul
    output_dimension = mask_mul.size
    rows = []
    path_weights = []
    weight_offset = 0
    for path in instructions:
        rows.append(
            [
                int(in_blocks[int(path["i_in"])]["offset"]),
                int(out_blocks[int(path["i_out"])]["offset"]),
                int(in_blocks[int(path["i_in"])]["multiplicity"]),
                int(out_blocks[int(path["i_out"])]["multiplicity"]),
                int(in_blocks[int(path["i_in"])]["components"]),
                int(weight_offset),
            ]
        )
        path_weights.append(dtype.type(float(path["path_weight"])))
        weight_offset += int(np.prod(path["path_shape"]))
    # The mask value each ir slot is multiplied by, in the exact spelling the
    # Python interlude uses (`mask_ir[parameter_index]`, parameter_index in
    # mul order).
    mask_by_ir = np.empty(output_dimension, dtype=dtype)
    packed_base = 0
    for block in out_blocks:
        multiplicity = int(block["multiplicity"])
        width = int(block["components"])
        for component in range(width):
            for channel in range(multiplicity):
                ir = int(block["offset"]) + component * multiplicity + channel
                mul = packed_base + channel * width + component
                mask_by_ir[ir] = mask_ir[mul]
        packed_base += multiplicity * width
    # The e-linear's per-node attribute rows are the model-element axis. Each
    # row is `output_dimension` wide, so the row count is weight/output, not
    # weight divided by the input multiplicity (which is already folded into
    # the one-hot instruction rows). A wrong count emits too few columns and
    # the instruction reads past them (real T20: 160 / 8 = 20, not 8).
    if output_dimension == 0 or weight.size % output_dimension != 0:
        raise ValueError(
            "node_embedding weight size "
            f"{weight.size} is not a whole number of {output_dimension}-wide "
            "attribute rows"
        )
    model_indices = np.arange(weight.size // output_dimension, dtype=np.int32)
    model_domain = sum(
        int(block["multiplicity"]) * int(block["components"]) for block in in_blocks
    )
    if model_indices.size != model_domain:
        raise ValueError(
            "node_embedding emits "
            f"{model_indices.size} attribute rows for a declared model domain "
            f"of {model_domain}"
        )
    return {
        "model_indices": model_indices,
        "instructions": np.asarray(rows, dtype=np.int32).reshape(
            -1, _EMBEDDING_INSTRUCTION_COLUMNS
        ),
        "path_weights": np.asarray(path_weights, dtype=dtype),
        "weights": weight,
        "output_mask": mask_by_ir,
    }


def linear_up_fold_descriptor(preparation, *, precision="float32"):
    """The layer-1 `linear_up` transpose descriptor (absolute pack offsets).

    Thirteen columns per path: input_base, output_base, input_multiplicity,
    output_multiplicity, components, weight_offset, mask_base, then the input
    block's l-major ``(prefix, level_width, within)`` and the output block's.
    The bases are node-major ir_mul offsets that select the path's elements;
    the l-major triples address them in the staged layer-input and ``up``
    tensors. The mask base resolves the path's output-block prefix, exactly
    the walk's `packed_base` in `_linear_reverse`. The path weights follow the
    pipeline precision.
    """

    from .mh1_pipeline_projection import lmajor_block_slots
    from .mh1_pipeline_walk import _pipeline_scalar_dtype

    dtype = _pipeline_scalar_dtype(precision)
    linear = preparation.layers[1]["pack"]["linears"]["linear_up"]
    input_slots = lmajor_block_slots(linear["input_blocks"])
    output_slots = lmajor_block_slots(linear["output_blocks"])
    rows = []
    path_weights = []
    for path in linear["instructions"]:
        input_index = int(path["input_block"])
        output_index = int(path["output_block"])
        input_block = linear["input_blocks"][input_index]
        output_block = linear["output_blocks"][output_index]
        packed_base = 0
        for block in linear["output_blocks"][:output_index]:
            packed_base += int(block["multiplicity"]) * int(block["components"])
        rows.append(
            [
                int(input_block["offset"]),
                int(output_block["offset"]),
                int(input_block["multiplicity"]),
                int(output_block["multiplicity"]),
                int(input_block["components"]),
                int(linear["weight_offset"]) + int(path["weight_offset"]),
                int(linear["mask_offset"]) + packed_base,
                *input_slots[input_index],
                *output_slots[output_index],
            ]
        )
        path_weights.append(dtype.type(float(path["path_weight"])))
    return (
        np.asarray(rows, dtype=np.int32).reshape(-1, _FOLD_INSTRUCTION_COLUMNS),
        np.asarray(path_weights, dtype=dtype),
    )


def _sorted_unique_species(node_types, neigh_types):
    """The sorted unique local species over a graph's node and neighbour rows.

    Both rows are exported row indices, so the set is what the l0 cache
    identity and the pair-spline tables are keyed on. The neighbour row
    carries one entry per directed edge, which is why the reduction stays in
    numpy: a Python set over that many boxed integers costs about twenty
    milliseconds at MD sizes, and `np.unique` already returns the sorted
    unique array.
    """

    species = np.concatenate(
        (np.asarray(node_types).ravel(), np.asarray(neigh_types).ravel())
    )
    return tuple(int(value) for value in np.unique(species))


class Mh1NativePipeline:
    """One configured bundle's native walk: static state + one workspace.

    Constructed once per configured bundle (the calculator's
    `_configure_mh1_pipeline_bundle`); `run` is called once per evaluation.
    Nothing here is process-global: two calculators hold two instances with
    two workspaces, so concurrent evaluations share only the loaded stage
    artifacts (whose launches are pure functions of their argument packets).
    """

    def __init__(
        self,
        evaluator,
        preparation,
        model_data,
        packet_extents,
        cutoff,
        *,
        precision="float32",
        model_identity=None,
        node_state_policy=None,
        tile_mode=None,
        tile_rows=None,
        l0_route="auto",
        l0_store=None,
        spline_store=None,
        _cache_max_entries=_MH1_L0_CACHE_ENTRIES,
        _cache_max_bytes=_MH1_L0_CACHE_BYTES,
    ):
        self.evaluator = evaluator
        self.preparation = preparation
        self.packet_extents = packet_extents
        self.cutoff = float(cutoff)
        self.precision = precision
        # The configured node-state retention policy, threaded into the
        # workspace's first sizing. ``None`` keeps the workspace's own
        # memory-space default (recompute-v1 on host, full-retention-v1 on
        # device); the calculator always passes its configured value so the
        # report and the residency agree.
        self.node_state_policy = node_state_policy
        # Task 3: the walk's tiling mode ("untiled"/"tiled") and an optional
        # pinned row count (0 selects from the recorded device window). ``None``
        # keeps the workspace's own default untiled mode; the calculator always
        # passes its configured values.
        self.tile_mode = tile_mode
        self.tile_rows = tile_rows
        # The layer-0 route this carrier may select: ``"auto"`` uses the
        # prepared factored entry when one is available, ``"legacy"`` never
        # does. A tiled walk needs ``"legacy"`` today because the staged
        # reverse refuses the factored route over a tile grid.
        if l0_route not in ("auto", "legacy"):
            raise ValueError(f"l0_route must be 'auto' or 'legacy'; got {l0_route!r}")
        self.l0_route = l0_route
        # M4.4 5C: the bounded prepared layer-0 cache and its lifecycle.
        # `OrderedDict` is the LRU order (front is least recently
        # prepared/used); eviction skips entries pinned for a forward+reverse
        # pair. Both ceilings bind; one oversize *current* entry is retained so
        # a valid 20-element set computes.
        #
        # The store is an object rather than carrier attributes because its
        # entries are model- and species-keyed, not graph-keyed: a carrier
        # rebuilt for a new neighbour graph over the same evaluator reuses one
        # and only re-binds `entry["prepared"]` to its own workspace. Preparing
        # one entry costs 3.80 s at 5,000 atoms.
        self._l0_store = (
            l0_store
            if l0_store is not None
            else _Mh1L0Store(
                max_entries=int(_cache_max_entries),
                max_bytes=int(_cache_max_bytes),
            )
        )
        # Keep the canonical full-model digest in the cache key even though
        # a new active set now needs only the retained layer-0 inputs.
        self.model_identity = (
            preparation.model_identity
            if model_identity is None
            else str(model_identity)
        )
        # The configured node-state retention policy, threaded into the
        # workspace's first sizing so its residency report describes the same
        # cells the walk binds. ``None`` keeps the workspace's own
        # memory-space default (recompute-v1 on host, full-retention-v1 on
        # device); the calculator always passes its configured value so the
        # report and the residency agree.
        if node_state_policy == "reuse-adjoints-v1":
            # The staged buffers are distinct views: no stage overwrites a
            # dead forward row with its adjoint, so this policy would retain
            # exactly what full retention retains while promising less.
            # Refuse the name rather than silently charge full retention.
            raise ValueError(
                "the staged MH-1 route does not implement "
                "'reuse-adjoints-v1': its buffers are distinct views, so the "
                "policy would retain exactly what 'full-retention-v1' "
                "retains. Use 'full-retention-v1' for the same footprint, or "
                "select the whole-module route, which does alias dead "
                "forward rows."
            )
        self.node_state_policy = node_state_policy
        self._dtype = np.float64 if precision == "float64" else np.float32
        self.widths = walk_workspace_widths(preparation)
        self.embedding_program = embedding_interlude_program(
            model_data, precision=precision
        )
        self.fold_instructions, self.fold_path_weights = linear_up_fold_descriptor(
            preparation, precision=precision
        )
        # M2.1 model-static layer-0 per-element tables: the reducer exports one
        # row per exported species. They are filled into the workspace once
        # (below), so no evaluation copies them again; only the per-node
        # species gather is derived per graph.
        reduced = preparation.reduced_arrays
        self.h0_model_indices = _int32(model_data["model_indices"])
        self._h0_model_indices_key = tuple(
            int(value) for value in self.h0_model_indices
        )
        rows = int(self.h0_model_indices.size)

        def _h0_rows(name):
            values = np.ascontiguousarray(np.asarray(reduced[name]), dtype=self._dtype)
            if rows == 0 or values.size % rows != 0:
                raise ValueError(
                    f"reduced {name} holds {values.size} elements, not a "
                    f"whole number of {rows} exported species rows"
                )
            return values.reshape(rows, values.size // rows)

        self.h0_up_rows = _h0_rows("h0_up")
        self.h0_skip_rows = _h0_rows("h0_skip")
        self.h0_residual_rows = _h0_rows("h0_residual")
        # M2.2 composed model-static tables (filled once below).
        self.h1_bias_rows = _h0_rows("H1_bias")
        # The final energy tail accumulates in FP64, so the per-species shift
        # stays FP64; H1_bias and the other tables feed Scalar GEMMs and follow
        # the pipeline width.
        self.atomic_energy_shift = np.ascontiguousarray(
            np.asarray(reduced["atomic_energy_shift"], dtype=np.float64).reshape(-1)
        )
        # The exported-species domain the graph's local element indices must
        # fall inside (the same check `node_species_index` applies).
        domain_values = model_data.get(
            "model_atomic_numbers", model_data["model_indices"]
        )
        domain = int(np.asarray(domain_values).size)
        if self.h0_model_indices.size:
            domain = max(domain, int(self.h0_model_indices.max()) + 1)
        self._h0_domain = domain
        self._h0_export_mask = np.zeros(domain, dtype=bool)
        self._h0_export_mask[self.h0_model_indices] = True
        # The model's fixed tables the packet names: the Bessel radial basis
        # (kept alive here, referenced by the workspace), the selected atomic
        # energies, and the readout scale/shift. The FP32 route keeps its
        # documented float32-quantized scale; the FP64 route uses the model's
        # double scale, because quantizing it would downcast model data.
        self.radial_basis = _float64(
            model_data["radial_embedding"]["basis"]["weights"]["values"]
        )
        self.atomic_energies = _float64(model_data["atomic_energies"]["values"])
        raw_scale = float(model_data["scale_shift"]["scale"]["values"][0])
        self.scale = (
            float(np.float32(raw_scale)) if precision == "float32" else raw_scale
        )
        self.shift = float(model_data["scale_shift"]["shift"]["values"][0])
        # Per-layer model-static table fields: the conditioned ir_mul mask and
        # the interaction extents the reverse chain's two stages address.
        self._layer_static = []
        for layer in (0, 1):
            prepared = preparation.layers[layer]
            dimensions = prepared["interaction_r"]["dimensions"]
            self._layer_static.append(
                {
                    "output_mask": np.ascontiguousarray(
                        prepared["mask_ir_mul"], dtype=self._dtype
                    ),
                    "message_edge_harmonics": int(prepared["extents_m"]["input_2"]),
                    "message_output": int(prepared["extents_m"]["output"]),
                    "radial_source_width": int(dimensions["input_1"]),
                }
            )
        # The fitted pair-splines in their launch precision depend only on
        # the model and vocabulary. Retain them across calculator cursors.
        self._spline_store = (
            spline_store
            if spline_store is not None and spline_store.matches(evaluator, preparation)
            else _Mh1SplineStore(evaluator, preparation)
        )
        self._spline_cache = self._spline_store.entries
        self._active_splines = None
        # The graph's sorted unique species set, computed once per graph. A
        # walk asks for it twice (the l0 cache identity and the spline
        # tables), and the neighbour rows carry one entry per directed edge,
        # so the reduction would otherwise run twice per walk over a
        # quarter-million integers. The entry holds copies, never the caller's
        # arrays: it is matched by content so an alchemical type swap that
        # rewrites those arrays in place is not served a stale set.
        self._vocabulary_entry = None
        self._workspace = None
        self._prepared_token = None
        self._bound_key = None
        self._bound_workspace = None
        self._last_route = None
        self._last_fallback_reason = None
        self._last_forward_report = None
        self._last_reverse_report = None
        # The carrier's workspace is not concurrently writable: serialize the
        # graph-prepare and timed run paths on one re-entrant lock. The lock is
        # re-entrant because `prepare` calls small helpers that may take it.
        self._lock = threading.RLock()

    @property
    def l0_store(self):
        """The prepared layer-0 store this carrier reads and re-binds.

        Keyed by the model identity, the sorted species vocabulary, and the
        precision, never by the graph, so a carrier rebuilt for a new
        neighbour graph may be handed another carrier's store.
        """

        return self._l0_store

    # The cache surface the carrier's prepare/run paths already use, backed by
    # the shared store so a rebuild over the same evaluator keeps it.
    @property
    def _l0_cache(self):
        return self._l0_store.entries

    @property
    def _cache_counters(self):
        return self._l0_store.counters

    @property
    def _l0_cache_bytes(self):
        return self._l0_store.bytes

    @_l0_cache_bytes.setter
    def _l0_cache_bytes(self, value):
        self._l0_store.bytes = int(value)

    @property
    def _cache_max_entries(self):
        return self._l0_store.max_entries

    @property
    def _cache_max_bytes(self):
        return self._l0_store.max_bytes

    @property
    def workspace(self):
        """The persistent carrier (``None`` until the first evaluation)."""

        return self._workspace

    def _graph_vocabulary(self, graph_state):
        """This graph's sorted unique local species, reduced once per graph.

        The graph's local type is the checkpoint/exported row index; the
        reduced h0 tables and the Task-1 preparation consume the mapped model
        element ``h0_model_indices[local]``. The neighbour rows carry one
        entry per directed edge, so the reduction spans a quarter-million
        integers; a walk asks for it twice, so it is matched by content and
        reused, which costs two array comparisons instead of two reductions.
        """

        node_types = np.asarray(graph_state["node_types"]).ravel()
        neigh_types = np.asarray(graph_state["neigh_types"]).ravel()
        cached = self._vocabulary_entry
        if (
            cached is not None
            and np.array_equal(cached[0], node_types)
            and np.array_equal(cached[1], neigh_types)
        ):
            return cached[2]
        vocabulary = _sorted_unique_species(node_types, neigh_types)
        self._vocabulary_entry = (node_types.copy(), neigh_types.copy(), vocabulary)
        return vocabulary

    def _active_vocabulary(self, graph_state):
        """This graph's sorted local species vocabulary (exported rows)."""

        return self._graph_vocabulary(graph_state)

    def _active_model_indices(self, vocabulary):
        """The sorted unique model elements named by a local vocabulary."""

        return tuple(
            sorted({int(self.h0_model_indices[int(local)]) for local in vocabulary})
        )

    def _l0_cache_key(self, vocabulary):
        """The prepared layer-0 cache identity (M4.4 5C).

        The token carries both the sorted local vocabulary and the exact
        local->model pairs, and separately the sorted unique active model
        indices the Task-1 preparation consumes. A permuted export therefore
        never aliases another local row's prepared set.
        """

        vocabulary = tuple(int(value) for value in vocabulary)
        mapping = tuple(
            (local, int(self.h0_model_indices[local])) for local in vocabulary
        )
        active = self._active_model_indices(vocabulary)
        return (
            self.model_identity,
            vocabulary,
            mapping,
            self._h0_model_indices_key,
            active,
            self.precision,
            _MH1_L0_ALGEBRA_VERSION,
        )

    @staticmethod
    def _prepared_bytes(prepared):
        """Actual NumPy bytes of one prepared table set (immutable payload)."""

        total = 0
        for name in (
            "basis",
            "grid",
            "sorted_active_model_indices",
            "model_index_to_compact",
        ):
            values = prepared.get(name)
            if values is not None:
                total += int(np.asarray(values).nbytes)
        for name in ("Q", "Q_transpose"):
            for matrix in prepared.get(name) or ():
                total += int(np.asarray(matrix).nbytes)
        return total

    @staticmethod
    def _prepared_metadata(prepared):
        if not prepared or not prepared.get("available"):
            return {
                "active_type_count": None,
                "hidden_width": None,
                "weight_count": None,
                "basis_width": None,
                "interval_count": None,
                "grid": None,
                "level_widths": None,
            }
        return {
            "active_type_count": int(prepared["T"]),
            "hidden_width": int(prepared["H"]),
            "weight_count": int(prepared["K"]),
            "basis_width": int(prepared["NB"]),
            "interval_count": int(prepared["intervals"]),
            "grid": tuple(float(value) for value in np.asarray(prepared["grid"])),
            "level_widths": tuple(
                int(np.asarray(matrix).shape[1]) for matrix in prepared["Q"]
            ),
        }

    @staticmethod
    def _prepare_reason(reason):
        """Map a Task-1 unavailable reason to the stable fallback prefix."""

        text = str(reason or "unknown preparation failure")
        if text.startswith("allocation_failure:"):
            return "l0_prepare_allocation_failed: " + text
        if (
            text.startswith("unsupported_shape:")
            or text.startswith("unsupported_model:")
            or text.startswith("unsupported:")
        ):
            return "l0_prepare_unavailable: " + text
        return "l0_prepare_failed: " + text

    def _build_l0_entry(self, key, active):
        """One cache miss: run the Task-1 preparation and index its payload."""

        prepared = None
        try:
            prepared = dict(
                symmetrix._mh1_prepare_l0_tables(
                    self.preparation.l0_source, list(active)
                )
            )
        except MemoryError as error:
            reason = f"allocation_failure: {error}"
        except Exception as error:  # noqa: BLE001 - named fallback, not a crash
            reason = f"{type(error).__name__}: {error}"
        else:
            reason = str(prepared.get("unavailable_reason", "") or "")
            if prepared.get("available"):
                reason = ""
        if reason:
            return {
                "key": key,
                "prepared": None,
                "available": False,
                "reason": self._prepare_reason(reason),
                "bytes": 0,
                "pinned": 0,
                "metadata": self._prepared_metadata(None),
            }
        return {
            "key": key,
            "prepared": prepared,
            "available": True,
            "reason": None,
            "bytes": self._prepared_bytes(prepared),
            "pinned": 0,
            "metadata": self._prepared_metadata(prepared),
        }

    def _evict_l0(self, keep_key):
        """Evict least-recently-prepared unpinned entries to both ceilings.

        The selected ``keep_key`` is never evicted, so a single entry larger
        than the byte ceiling remains resident (the 20-element correctness
        case). If every candidate is pinned the temporary overflow stands;
        cache pressure never refuses an evaluation.
        """

        while (
            len(self._l0_cache) > self._cache_max_entries
            or self._l0_cache_bytes > self._cache_max_bytes
        ):
            victim = next(
                (
                    key
                    for key, entry in self._l0_cache.items()
                    if key != keep_key and entry["pinned"] == 0
                ),
                None,
            )
            if victim is None:
                break
            entry = self._l0_cache.pop(victim)
            self._l0_cache_bytes -= entry["bytes"]
            self._cache_counters["cache_evictions"] += 1
            if self._bound_key == victim:
                # The bound tables stay alive in the workspace (the C++
                # binding owns them); a future prepare re-binds because the
                # token/lookup no longer selects this entry.
                self._bound_key = None

    def _token_id(self, key, metadata):
        payload = {
            "model_identity": key[0],
            "vocabulary": list(key[1]),
            "mapping": [list(pair) for pair in key[2]],
            "model_indices": list(key[3]),
            "active": list(key[4]),
            "precision": key[5],
            "algebra_version": key[6],
            "metadata": metadata,
        }
        return hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), default=str
            ).encode()
        ).hexdigest()

    def prepare(self, graph_state, *, num_nodes, num_edges):
        """Prepare one graph's splines, active set, and bounded layer-0 entry.

        This hook is the only place preparation and workspace growth may
        happen. It runs outside the timed native walk: pair-spline fitting and
        conversion, exact sorted active-model extraction, the Task-1
        ``_mh1_prepare_l0_tables`` preparation, cache lookup/eviction, workspace
        growth, and the native prepared-table binding all live here.
        """

        from .mh1_pipeline_walk import validate_graph_state

        num_nodes = int(num_nodes)
        num_edges = int(num_edges)
        validate_graph_state(graph_state)
        self._validate_h0_species(graph_state["node_types"])
        with self._lock:
            workspace = self._ensure_workspace(num_nodes, num_edges)
            self._layer_tables(graph_state)
            vocabulary = self._active_vocabulary(graph_state)
            key = self._l0_cache_key(vocabulary)
            entry = self._l0_cache.get(key)
            if entry is not None:
                self._l0_cache.move_to_end(key)
                self._cache_counters["cache_hits"] += 1
            else:
                self._cache_counters["cache_misses"] += 1
                self._cache_counters["preparations"] += 1
                entry = self._build_l0_entry(
                    key, self._active_model_indices(vocabulary)
                )
                self._l0_cache[key] = entry
                self._l0_cache_bytes += entry["bytes"]
                self._evict_l0(keep_key=key)
            if entry["available"]:
                if self._bound_key != key or self._bound_workspace is not workspace:
                    try:
                        self.evaluator._bind_mh1_pipeline_factored_l0(
                            workspace, entry["prepared"]
                        )
                    except Exception as error:  # noqa: BLE001 - named fallback
                        self._l0_cache_bytes -= entry["bytes"]
                        entry.update(
                            prepared=None,
                            available=False,
                            reason=(
                                "l0_prepare_failed: native table binding: "
                                f"{type(error).__name__}: {error}"
                            ),
                            bytes=0,
                        )
                        self._bound_key = None
                    else:
                        self._bound_key = key
                        self._bound_workspace = workspace
            else:
                self._bound_key = None
            metadata = entry["metadata"]
            token = {
                "key": key,
                "token_id": self._token_id(key, metadata),
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "available": bool(entry["available"]),
                "metadata": metadata,
            }
            self._prepared_token = token
            return token

    def _device_memory_window(self):
        """The walk device's (free, total) bytes for the tile-row policy.

        Reads the evaluator's recorded geometry (the whole-module's testing
        override or the live CUDA/HIP query). A host build reports (0, 0),
        which the native policy turns into its 512-row default.
        """

        value = getattr(self.evaluator, "execution_geometry_device_memory", None)
        if not value:
            return 0, 0
        return int(value[0]), int(value[1])

    def _ensure_workspace(self, num_nodes, num_edges):
        """Size the carrier for this graph (growth-only), filling the
        model-static parameter arenas once."""

        workspace = self._workspace
        if workspace is None:
            free_bytes, total_bytes = self._device_memory_window()
            workspace = symmetrix._mh1_pipeline_workspace(
                self.packet_extents,
                self.widths,
                num_nodes,
                num_edges,
                self.precision,
                node_state_policy=self.node_state_policy or "",
                tile_mode=self.tile_mode or "",
                tile_rows=self.tile_rows or 0,
                free_bytes=free_bytes,
                total_bytes=total_bytes,
            )
            if (
                self.node_state_policy is not None
                and workspace.node_state_policy != self.node_state_policy
            ):
                raise RuntimeError(
                    "the MH1 workspace did not retain the configured "
                    f"node_state_policy {self.node_state_policy!r}: the carrier "
                    f"reports {workspace.node_state_policy!r}"
                )
            workspace.set_read_only_tables(
                self.radial_basis,
                self.atomic_energies,
                self.cutoff,
                self.scale,
                self.shift,
            )
            workspace.set_h0_tables(
                self.h0_up_rows,
                self.h0_skip_rows,
                self.h0_residual_rows,
                self.h0_model_indices,
            )
            workspace.set_h1_tables(
                self.h1_bias_rows,
                self.atomic_energy_shift,
            )
            self._fill_parameters(workspace)
            self._workspace = workspace
        else:
            # A changed policy must re-size: install it before `ensure` so the
            # `sized_node_state_policy` mismatch re-runs the growth-only sizing
            # rather than silently keeping the old layout.
            if (
                self.node_state_policy is not None
                and workspace.node_state_policy != self.node_state_policy
            ):
                workspace.node_state_policy = self.node_state_policy
            workspace.ensure(self.packet_extents, self.widths, num_nodes, num_edges)
        return workspace

    def _fill_parameters(self, workspace):
        """Fill every packet arena from the walk preparation (model-static).

        The arenas' contents are the ones the Python walk hands to its
        launches: the artifact linear pack sliced by the node-program pack's
        declared field extents, the folded product coefficients, and the
        readout parameters (M5 Task 3 R2: the walk assembles its own arenas
        from the renderer-projected offsets).
        """

        for layer in (0, 1):
            prepared = self.preparation.layers[layer]
            pack = prepared["pack"]
            linear = np.ascontiguousarray(prepared["parameters"], dtype=self._dtype)
            for name in ("linear_up", "linear_res", "skip", "linear_1", "linear_2"):
                entry = pack["linears"][name]
                start = int(entry["weight_offset"])
                end = start + int(entry["parameter_count"])
                workspace.set_parameter(f"layer_{layer}.{name}", linear[start:end])
            entry = pack["product_linear"]
            start = int(entry["weight_offset"])
            end = start + int(entry["parameter_count"])
            workspace.set_parameter(f"layer_{layer}.product_linear", linear[start:end])
            normalization_offset = int(pack["normalization_offset"])
            workspace.set_parameter(
                f"layer_{layer}.normalization_alpha_beta",
                linear[normalization_offset:],
            )
            workspace.set_parameter(
                f"layer_{layer}.folded_correlation_coefficients",
                np.ascontiguousarray(prepared["product_parameters"], dtype=self._dtype),
            )
            if prepared["product_weights"] is not None:
                workspace.set_parameter(
                    f"layer_{layer}.product_tree_weights",
                    np.ascontiguousarray(
                        prepared["product_weights"], dtype=self._dtype
                    ),
                )
            workspace.set_parameter(
                f"layer_{layer}.readout",
                np.ascontiguousarray(
                    self.preparation.readout_parameters[layer], dtype=self._dtype
                ),
            )

    def _spline_vocabulary(self, graph_state):
        """The graph's global species set, as the C++ preparation orders it."""

        return self._graph_vocabulary(graph_state)

    def _cached_layer_tables(self, graph_state):
        """Read-only lookup of this vocabulary's prepared layer tables."""

        vocabulary = self._spline_vocabulary(graph_state)
        if self._active_splines is not None and self._active_splines[0] == vocabulary:
            return self._active_splines[1]
        return self._spline_cache.get(vocabulary)

    def _layer_tables(self, graph_state):
        """One evaluation's static fields and fitted pair-spline tables."""

        vocabulary = self._spline_vocabulary(graph_state)
        self._spline_store.sync_limits(self.evaluator)
        cached = self._spline_store.find(vocabulary)
        if (
            cached is None
            and self._active_splines is not None
            and self._active_splines[0] == vocabulary
        ):
            cached = self._active_splines[1]
        if cached is None:
            from .mh1_pipeline_walk import reverse_panel_parameters

            self.evaluator._prepare_mh1_pair_splines(
                _int32(graph_state["node_types"]),
                _int32(graph_state["neigh_types"]),
                self.preparation.l0_source,
            )
            splines = self.evaluator.mh1_pair_spline_tables(as_arrays=True)
            global_types = _int32(splines["global_types"])
            cached = []
            for layer in (0, 1):
                artifact = splines["layers"][layer]
                static = self._layer_static[layer]
                prepared = self.preparation.layers[layer]
                cached.append(
                    {
                        "coefficients": np.ascontiguousarray(
                            artifact["coefficients"], dtype=self._dtype
                        ),
                        "edge_types": int(artifact["edge_types"]),
                        "intervals": int(artifact["intervals"]),
                        "functions": int(artifact["functions"]),
                        "h": float(artifact["h"]),
                        "x0": float(artifact["x0"]),
                        "global_types": global_types,
                        "output_mask": static["output_mask"],
                        "message_edge_harmonics": static["message_edge_harmonics"],
                        "message_output": static["message_output"],
                        "radial_source_width": static["radial_source_width"],
                        # The reverse panel arena is model-static; convert it
                        # here (in the prepare path), never in the timed walk.
                        "prepared_reverse_weights": np.ascontiguousarray(
                            reverse_panel_parameters(
                                prepared["pack"],
                                prepared["parameters"],
                                dtype=self._dtype,
                            ),
                            dtype=self._dtype,
                        ),
                    }
                )
            self._spline_store.insert(vocabulary, cached)
        self._active_splines = (vocabulary, cached)
        return cached

    def _validate_h0_species(self, node_types):
        """Refuse a graph local type outside the exported species rows.

        The composition maps ``local -> h0_model_indices[local]`` before the
        prepared active set and the reduced table rows; an out-of-range local
        row would silently read another species' mapping, so it is refused
        here with the same wording the Python walk uses for an unavailable
        export.
        """

        values = np.asarray(node_types, dtype=np.int64)
        rows = int(self.h0_model_indices.size)
        if values.size and (values.min() < 0 or values.max() >= rows):
            raise ValueError(
                "node_types contains a local element index outside the "
                "exported species rows"
            )

    def record_session_walk(self, forward_report, reverse_report):
        """Record a cursor-driven walk for `diagnostics()`.

        A `PipelineSession` drives the staged cursor itself, so the whole-pass
        `run` never sees that walk and never selects a layer-0 route for it.
        The reports name the route the stages took, and an absent fallback
        reason means no fallback was taken rather than one left unstated.
        """

        forward = dict(forward_report)
        self._record_walk_report(
            forward,
            dict(reverse_report),
            str(forward.get("l0_route", "legacy")),
            forward.get("l0_fallback_reason") or None,
        )

    def _record_walk_report(
        self, forward_report, reverse_report, route, fallback_reason
    ):
        """Store one walk's reports and the route it actually selected."""

        reverse_route = reverse_report.get("l0_route", "legacy")
        reverse_reason = reverse_report.get("l0_fallback_reason") or None
        if reverse_route != "factored" or reverse_reason:
            route = "legacy"
            if reverse_reason:
                fallback_reason = (
                    reverse_reason
                    if str(reverse_reason).startswith("l0_")
                    else "l0_prepare_unavailable: " + str(reverse_reason)
                )
        with self._lock:
            self._last_forward_report = dict(forward_report)
            self._last_reverse_report = dict(reverse_report)
            self._last_route = "factored" if route == "factored" else "legacy"
            self._last_fallback_reason = (
                None if self._last_route == "factored" else fallback_reason
            )

    def diagnostics(self):
        """Deterministic snapshot of the carrier's lifecycle and last route.

        Preparation and workspace growth are only expected in `prepare`; the
        timed counters therefore stay zero on a warm supported graph, which is
        what official benchmarks assert. Launch counters come from the last
        explicit native reports.
        """

        with self._lock:
            snapshot = dict(self._cache_counters)
            snapshot["radial_table_cache"] = self.evaluator.radial_table_cache_report()
            snapshot["radial_table_cache"]["launch_set"] = self._spline_store.report()
            snapshot["cache_entries"] = len(self._l0_cache)
            snapshot["cache_bytes"] = int(self._l0_cache_bytes)
            snapshot["cache_pinned_entries"] = sum(
                1 for entry in self._l0_cache.values() if entry["pinned"]
            )
            snapshot["route"] = self._last_route
            snapshot["fallback_reason"] = self._last_fallback_reason
            snapshot["algebra_version"] = _MH1_L0_ALGEBRA_VERSION
            token = self._prepared_token
            snapshot["selected_token"] = None if token is None else token["token_id"]
            metadata = None if token is None else token["metadata"]
            if metadata is not None:
                snapshot.update(metadata)
            else:
                snapshot.update(self._prepared_metadata(None))
            forward = self._last_forward_report or {}
            reverse = self._last_reverse_report or {}
            for name in (
                "l0_route",
                "l0_fallback_reason",
                "factored_r0_launches",
                "factored_h0_launches",
                "legacy_l0_r0_launches",
                "legacy_l0_h0_launches",
                "projection_gemms",
                "l0_projection_backend",
                "tile_mode",
                "tile_rows",
                "tile_count",
            ):
                snapshot[name] = forward.get(name)
            for name in (
                "l0_route",
                "l0_fallback_reason",
                "factored_r0_reverse_launches",
                "factored_h0_reverse_launches",
                "legacy_l0_r0_reverse_launches",
                "legacy_l0_h0_reverse_launches",
            ):
                snapshot["reverse_" + name] = reverse.get(name)
            return snapshot

    def run(self, graph_state, *, num_nodes, num_edges, volume):
        """Run the forward then the reverse composition for one graph.

        `graph_state` is the calculator's assembled host graph (the same dict
        the Python walk consumes, plus this class's own spline-table cache).
        Returns the per-node energies (float64), the per-atom forces
        (num_nodes x 3, float64), and the 3x3 stress tensor (float64), each a
        copy: the workspace's buffers are reused by the next evaluation.

        `run` consumes the token `prepare` published. A missing, stale, or
        evicted token selects the already-prepared legacy route with a named
        reason; it never prepares, converts, inserts/evicts cache entries,
        binds tables, or grows the workspace inside this timed walk.

        The forces and the stress are the reverse composition's own
        reductions (M6 Task 2): `reduce_node_forces` merges the directed edge
        forces in the monolith's event order, and `reduce_stress` accumulates
        the virial of those forces at `volume`. The directed buffer itself
        stays native - the chain writes it from the graph and no caller copies
        it out.
        """

        # The native entry validates pointers and counts, not the values: a
        # sender index is a node index the radial stages gather through, so an
        # out-of-graph sender has to be refused here, before a single stage
        # reads the graph (M5 Task 9 fix wave F3; the Python walk's own entry
        # runs the same comparison-only check).
        from .mh1_pipeline_walk import validate_graph_state

        num_nodes = int(num_nodes)
        num_edges = int(num_edges)
        validate_graph_state(graph_state)
        self._validate_h0_species(graph_state["node_types"])
        with self._lock:
            workspace = self._workspace
            if workspace is None:
                raise RuntimeError(
                    "Mh1NativePipeline.run requires prepare() to have sized the "
                    "carrier for this graph"
                )
            if workspace.num_nodes < num_nodes or workspace.num_edges < num_edges:
                raise RuntimeError(
                    "Mh1NativePipeline.prepare() must size the carrier for a "
                    "graph larger than the prepared extents"
                )
            # Task 3: a tiled walk freezes its fixed grid before the forward
            # (selecting from the recorded device window, or pinning the
            # configured `execution_mh1_tile_rows`). The untiled walk leaves the
            # grid empty and the release path untouched.
            if str(workspace.tile_mode) == "tiled":
                workspace.begin_walk(num_nodes)
            before_bytes = int(workspace.carrier_bytes)
            tables = self._cached_layer_tables(graph_state)
            if tables is None:
                raise RuntimeError(
                    "Mh1NativePipeline.run requires prepare() to have fitted "
                    "this graph's layer tables; run never prepares, converts, "
                    "or inserts them"
                )
            # R1 keepalive: every array below is a live Python object for the
            # duration of both native calls (the locals alone would suffice;
            # the tuple makes the contract explicit and survives a future
            # refactor).
            node_types = _int32(graph_state["node_types"])
            num_neigh = _int32(graph_state["num_neigh"])
            neigh_types = _int32(graph_state["neigh_types"])
            sources = _int32(graph_state["sources"])
            radius = _float64(graph_state["radius"])
            xyz = _float64(graph_state["xyz"])
            harmonics = np.ascontiguousarray(
                graph_state["harmonics"], dtype=self._dtype
            )
            keepalive = (
                node_types,
                num_neigh,
                neigh_types,
                sources,
                radius,
                xyz,
                harmonics,
                tables,
                self.embedding_program,
            )
            program = self.embedding_program
            common = (
                workspace,
                node_types,
                num_neigh,
                neigh_types,
                sources,
                radius,
                harmonics,
                program["model_indices"],
                program["instructions"],
                program["path_weights"],
                program["weights"],
                program["output_mask"],
                tables,
            )
            token = self._prepared_token
            entry = None
            fallback_reason = None
            if self.l0_route == "legacy":
                fallback_reason = (
                    "l0_route_legacy: the caller selected the legacy layer-0 " "route"
                )
            elif token is None:
                fallback_reason = (
                    "l0_token_missing: no prepared layer-0 token for this carrier"
                )
            else:
                vocabulary = self._active_vocabulary(graph_state)
                expected = self._l0_cache_key(vocabulary)
                if token["key"] != expected:
                    fallback_reason = (
                        "l0_token_stale: prepared token does not match this "
                        "graph's sorted species vocabulary and mapping"
                    )
                elif num_nodes > token["num_nodes"] or num_edges > token["num_edges"]:
                    fallback_reason = (
                        "l0_token_stale: prepared extents do not cover this graph"
                    )
                else:
                    entry = self._l0_cache.get(token["key"])
                    if entry is None:
                        fallback_reason = (
                            "l0_entry_evicted: the prepared layer-0 entry is no "
                            "longer cached"
                        )
                    elif not entry["available"]:
                        fallback_reason = entry["reason"]
                    elif (
                        self._bound_key != token["key"]
                        or self._bound_workspace is not workspace
                    ):
                        fallback_reason = (
                            "l0_prepare_unavailable: the prepared layer-0 tables "
                            "are not bound to this carrier"
                        )
            if fallback_reason is None:
                entry["pinned"] += 1
                self._cache_counters["cache_pins"] += 1
                try:
                    forward_report = (
                        self.evaluator._execute_mh1_pipeline_forward_factored(
                            *common, None, use_bound=True
                        )
                    )
                    reverse_report = self.evaluator._execute_mh1_pipeline_reverse(
                        workspace,
                        node_types,
                        num_neigh,
                        neigh_types,
                        sources,
                        radius,
                        xyz,
                        harmonics,
                        tables,
                        self.fold_instructions,
                        self.fold_path_weights,
                        float(volume),
                        request_factored=True,
                    )
                finally:
                    entry["pinned"] -= 1
                route = forward_report.get("l0_route", "legacy")
                if route != "factored":
                    report_reason = (
                        forward_report.get("l0_fallback_reason")
                        or "the native factored route was not selected"
                    )
                    fallback_reason = (
                        report_reason
                        if report_reason.startswith("l0_")
                        else "l0_prepare_unavailable: " + report_reason
                    )
            else:
                forward_report = self.evaluator._execute_mh1_pipeline_forward(*common)
                reverse_report = self.evaluator._execute_mh1_pipeline_reverse(
                    workspace,
                    node_types,
                    num_neigh,
                    neigh_types,
                    sources,
                    radius,
                    xyz,
                    harmonics,
                    tables,
                    self.fold_instructions,
                    self.fold_path_weights,
                    float(volume),
                )
                route = forward_report.get("l0_route", "legacy")
            reverse_route = reverse_report.get("l0_route", "legacy")
            reverse_reason = reverse_report.get("l0_fallback_reason") or None
            if reverse_route != "factored" or reverse_reason:
                route = "legacy"
                if reverse_reason:
                    fallback_reason = (
                        reverse_reason
                        if str(reverse_reason).startswith("l0_")
                        else "l0_prepare_unavailable: " + str(reverse_reason)
                    )
            self.evaluator._release_mh1_pipeline_walk_buffers(workspace)
            after_bytes = int(workspace.carrier_bytes)
            if after_bytes > before_bytes:
                self._cache_counters["timed_workspace_growth_bytes"] += (
                    after_bytes - before_bytes
                )
            self._record_walk_report(
                forward_report, reverse_report, route, fallback_reason
            )
            # The FP32 route's Python-walk carrier exposes the slot as
            # `payload`; the FP64 workspace refuses that payload and exposes
            # the same accumulators through the width-neutral observation
            # surface.
            buffers = workspace.reduction_buffers()
            energies = np.array(buffers["node_energies"][:num_nodes], dtype=np.float64)
            forces = np.array(
                buffers["node_forces"][: 3 * num_nodes], dtype=np.float64
            ).reshape((num_nodes, 3))
            stress = np.array(
                workspace.reverse_scratch()["stress"], dtype=np.float64
            ).reshape((3, 3))
            del keepalive
            return energies, forces, stress
