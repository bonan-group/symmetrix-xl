#pragma once

// MH1 pipeline walk workspace (M5 Task 3): the Kokkos-backed carrier the
// sequence walk hands from slot to slot, plus the graph scratch and the
// parameter arenas one admitted packet is built from.
//
// Three properties are load-bearing here:
//
// - **The walk owns its memory (R3).** Every buffer is a member view of one
//   workspace, allocated once per (topology, graph-extent) pair. Nothing is
//   borrowed from the monolith's execution arena: the monolith reallocates
//   its own views when a graph grows, so a walk that pointed into them would
//   move under a launch. Growth is realloc-with-capacity and only happens
//   inside `ensure_mh1_pipeline_workspace`; between launches `data()` is
//   stable.
// - **One workspace serves every slot.** The payload is one buffer set; the
//   forward slots fill it in sequence order and the descending mirror
//   consumes it, exactly as the host executor's `Mh1PipelineSlotState` did.
//   There is no per-slot allocation.
// - **Host and device capable.** Each buffer keeps a view in the default
//   execution space's memory (the launch side) and a host view (the
//   observation/assembly side). On a host execution space the two name the
//   same allocation; on a device build the host view is a mirror and
//   `sync_to_device`/`sync_to_host` are the only crossings. The parameter
//   arenas are assembled on the host and pushed to the device before the
//   packet is taken, so a device walk launches with one deep copy instead of
//   a per-launch round trip.
//
// The parameter arenas are sized, and addressed, by the packet's own
// dynamic-field table (`mh1_pipeline_packet.hpp`): one arena per
// `Mh1PipelineDynamicField`, with the logical element count resolved through
// `mh1_pipeline_field_logical_elements` from the declared topology. The
// packet itself is then the existing single mapping
// (`build_mh1_pipeline_packet`) over those arenas — no second pointer table.

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "mh1_cublas_phase.hpp"
#include "mh1_l0_tables.hpp"
#include "mh1_pipeline_compact_graph.hpp"
#include "mh1_pipeline_packet.hpp"

namespace symmetrix::mh1_pipeline {

// One walk buffer: a launch-side view plus its host view. `Value` is float
// for the tensor arenas and double for the energy/force accumulators, whose
// precision is the oracle's own.
template <typename Value>
struct Mh1PipelineBuffer {
    using view_type = Kokkos::View<Value*, Kokkos::LayoutRight>;
    using host_view_type =
        Kokkos::View<Value*, Kokkos::LayoutRight, Kokkos::HostSpace>;
    // Host builds alias one allocation; device builds keep a host mirror,
    // which is allocated on first use rather than with the launch view: no
    // walk reads host memory for a node tensor unless it takes a view or an
    // environment assignment writes through the mirror, and at 5,000 atoms
    // the eager mirror was 3,901 MiB of host memory that nothing read.
    static constexpr bool mirrored =
        !std::is_same_v<typename view_type::memory_space, Kokkos::HostSpace>;
    static_assert(!mirrored || !std::is_same_v<view_type, host_view_type>,
        "A mirrored buffer must have distinct device and host view types.");

    view_type view;
    host_view_type host;

    std::size_t size() const
    {
        return static_cast<std::size_t>(view.extent(0));
    }
    bool empty() const { return size() == 0; }
    Value* device_data() const { return view.data(); }
    // The host mirror, materialised at the current extent on first use. Its
    // contents are whatever a writer put there, or what `sync_to_host` last
    // pulled; a fresh mirror is zero-filled like a fresh launch view, so a
    // write-through path that covers only part of the buffer publishes zeros
    // to the launch side rather than uninitialised memory.
    Value* host_data()
    {
        ensure_host_mirror();
        return host.data();
    }
    const Value* host_data() const { return host.data(); }
    // The host mirror's own bytes, reported apart from the launch-side
    // allocation so a capacity model can name both.
    std::size_t mirror_bytes() const
    {
        if constexpr (mirrored)
            return static_cast<std::size_t>(host.extent(0)) * sizeof(Value);
        return 0;
    }
    // The memory this buffer owns: the launch-side allocation plus, on a
    // mirrored (device) build, the host mirror. Host builds alias one
    // allocation, so they count once.
    std::size_t bytes() const
    {
        const std::size_t element = sizeof(Value);
        std::size_t total = size() * element;
        if constexpr (mirrored)
            total += static_cast<std::size_t>(host.extent(0)) * element;
        return total;
    }

    // Growth-only: a buffer that already holds `elements` keeps its memory,
    // so a launch never sees its data pointer move. Fresh allocations are
    // zero-filled (deterministic accumulators for every read-modify-write
    // field the access contracts declare).
    void reserve(const std::size_t elements)
    {
        if (elements <= size())
            return;
        allocate(elements);
    }
    // Exact sizing, for a caller that owns the buffer's contents (the
    // qualification harness assigns a whole array).
    void resize(const std::size_t elements)
    {
        if (elements == size())
            return;
        allocate(elements);
    }
    // Release the storage a caller no longer needs between walks. This is the
    // boundary operation for one-time validation scratch: the owned memory is
    // returned, the buffer is empty, and a later `reserve` re-allocates from
    // scratch. It is never called during a launch, so no data pointer moves
    // under one, and a steady-state walk that no longer needs the buffer
    // allocates nothing.
    void release()
    {
        view = view_type{};
        host = host_view_type{};
    }
    // How many times this buffer actually (re)allocated. A grow-only `reserve`
    // that the current capacity already covers leaves it unchanged, so a
    // steady-state evaluation can be proven allocation-free from the
    // diagnostic surface instead of inferred from a capacity counter.
    std::uint64_t allocation_generation() const
    {
        return allocation_generation_;
    }
    // Push the mirror to the launch side. A writer materialised the mirror
    // through `host_data()` before writing it, so nothing is allocated here;
    // a buffer whose mirror was never materialised has nothing to push, and
    // the launch side already holds the zero fill `allocate` gave it.
    void sync_to_device() const
    {
        if constexpr (mirrored) {
            if (host.extent(0) == view.extent(0))
                Kokkos::deep_copy(view, host);
        }
    }
    // Pull the launch side into the mirror, materialising it on first read.
    void sync_to_host()
    {
        if constexpr (mirrored) {
            ensure_host_mirror();
            Kokkos::deep_copy(host, view);
        }
    }

private:
    void ensure_host_mirror()
    {
        if constexpr (mirrored) {
            const std::size_t elements = size();
            if (static_cast<std::size_t>(host.extent(0)) == elements)
                return;
            host = host_view_type(
                Kokkos::view_alloc("mh1 pipeline buffer host"),
                elements);
            // A fresh launch view is zero-filled; the mirror matches it, so a
            // partially written mirror cannot publish uninitialised bytes.
            Kokkos::deep_copy(host, Value(0));
        }
    }
    void allocate(const std::size_t elements)
    {
        view = view_type("mh1 pipeline buffer", elements);
        if constexpr (mirrored) {
            host = host_view_type{};
        } else {
            host = view;
        }
        ++allocation_generation_;
    }

    // Incremented only by `allocate`, i.e. only when this buffer's storage is
    // actually replaced.
    std::uint64_t allocation_generation_ = 0;
};

using Mh1PipelineFloatBuffer = Mh1PipelineBuffer<float>;
using Mh1PipelineDoubleBuffer = Mh1PipelineBuffer<double>;
using Mh1PipelineIndexBuffer = Mh1PipelineBuffer<int>;

// Per-layer forward buffers and reverse adjoints shared by the slots of one
// interaction layer. The slots of a layer write here and the next slot of the
// walk reads what the previous one wrote, in both directions:
//
//   e        -> embeddings (layer 0)
//   r_l/m_l  -> messages (+ node density from the radial forward)
//   h_l      -> node_program
//   readout  -> node_program_adjoint, the adjoint seeding that starts the
//               descending mirror
//
// No per-edge weight table is carried: the conditioning slots (c_l) are
// superseded, so no launched stage writes or reads one.
//
// Reverse slots accumulate into the adjoints; the binding that launches an
// access-`read_modify_write` stage owns its zero-fill, exactly as before.
//
// `Scalar` is the pipeline's compute precision: float for the FP32 route
// (the historical buffer set, unchanged) and double for the full-FP64 route.
// The energy/force/stress accumulators stay `double` in both, which is the
// oracle's own precision.
template <typename Scalar>
struct Mh1PipelineLayerStateT {
    Mh1PipelineBuffer<Scalar> embeddings;
    Mh1PipelineBuffer<Scalar> messages;
    Mh1PipelineBuffer<Scalar> densities;
    Mh1PipelineBuffer<Scalar> node_program;
    Mh1PipelineBuffer<Scalar> embeddings_adjoint;
    Mh1PipelineBuffer<Scalar> messages_adjoint;
    Mh1PipelineBuffer<Scalar> densities_adjoint;
    Mh1PipelineBuffer<Scalar> node_program_adjoint;
};

using Mh1PipelineLayerState = Mh1PipelineLayerStateT<float>;
using Mh1PipelineLayerStateF64 = Mh1PipelineLayerStateT<double>;

// The payload one sequence walk carries: graph extents, the admitted
// topology, one layer record per declared layer, and the model-wide forward
// and adjoint accumulators. Buffers start empty — `ensure` sizes them from
// the declared extents, and a slot may still resize what it produces.
template <typename Scalar>
struct Mh1PipelineSlotStateT {
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
    Mh1PipelineTopology topology;
    std::vector<Mh1PipelineLayerStateT<Scalar>> layers;
    // Model-wide carriers: the embedding interlude's forward output (the
    // layer-0 node attributes) and the model-wide accumulators. The per-layer
    // node features of layer > 0 live in their own layer record, and each
    // layer's node-state adjoint is its layer record's `node_program_adjoint`
    // (the readout seeds those, there is no separate seeding buffer).
    Mh1PipelineBuffer<Scalar> node_embeddings;
    Mh1PipelineDoubleBuffer node_energies;
    Mh1PipelineDoubleBuffer node_forces;
    Mh1PipelineDoubleBuffer directed_forces;
};

using Mh1PipelineSlotState = Mh1PipelineSlotStateT<float>;
using Mh1PipelineSlotStateF64 = Mh1PipelineSlotStateT<double>;

// Payload sized by one admitted topology: one layer record per declared layer
// and nothing else. Graph extents and buffers stay empty until the workspace
// sizes them, which is the only party that knows the graph.
template <typename Scalar>
Mh1PipelineSlotStateT<Scalar> make_mh1_pipeline_slot_state(
    const Mh1PipelineTopology& topology);

// Declared tensor widths of one interaction layer, in elements per node (or
// per edge for `edge_weights`). These are the launched stages' own
// dimensions — they come from the v4 node contract projection the renderers
// consume, never from literals: `layer_input` is the skip linear's input
// (the `e` interlude's output at layer 0), `messages` the radial output the
// `h` stage consumes, `up`/`pre_gate`/`interaction_output` the `h` stage's
// retained tensors, and `layer_output` the product output the readout
// consumes.
//
// `edge_weights` is the conditioned per-edge width. No workspace buffer is
// sized from it — the conditioning slots are superseded, so no launched stage
// writes or reads a per-edge weight table. It is declared because the
// message reverse's CI-only zero-adjoint proof sizes its own per-edge weight
// arena from it, and that proof's weight-adjoint check is only meaningful at
// a non-zero width.
// non-zero width.
struct Mh1PipelineLayerWidths {
    std::size_t layer_input = 0;
    std::size_t messages = 0;
    std::size_t edge_weights = 0;
    std::size_t up = 0;
    std::size_t pre_gate = 0;
    std::size_t interaction_output = 0;
    std::size_t layer_output = 0;
    std::size_t gated = 0;
    std::size_t density_path_values = 0;
};

struct Mh1PipelineWalkWidths {
    std::array<Mh1PipelineLayerWidths, mh1_pipeline_layer_capacity> layers{};
};

// One layer's walk-private stage scratch: the `h` stage's retained tensors
// and the reverse-side adjoints. These are not part of the cross-slot
// payload (they belong to one stage's launch), but the walk owns them so no
// launch allocates: `up` is linear_res' input, `pre_gate` the normalization
// seam, `interaction_output` linear_2's output, and the adjoints are the
// reverse stage's outputs.
template <typename Scalar>
struct Mh1PipelineLayerWorkspaceT {
    Mh1PipelineBuffer<Scalar> up;
    Mh1PipelineBuffer<Scalar> pre_gate;
    Mh1PipelineBuffer<Scalar> interaction_output;
    Mh1PipelineBuffer<Scalar> previous_adjoint;
    Mh1PipelineBuffer<Scalar> message_adjoint;
    Mh1PipelineBuffer<Scalar> up_adjoint;
    Mh1PipelineBuffer<Scalar> density_adjoint;
    Mh1PipelineBuffer<Scalar> gated;
    Mh1PipelineBuffer<Scalar> skip_block;
    Mh1PipelineBuffer<Scalar> contracted;
    // Layer 1's forward residual GEMM writes this row while `pre_gate` still
    // holds the bare `linear_1` product; the register-resident gate adds it
    // last. It is one launch's scratch (never retained), and it is exactly as
    // wide as `pre_gate` because both hold a `linear_res` whole-node row.
    Mh1PipelineBuffer<Scalar> residual_output;
    Mh1PipelineBuffer<Scalar> pre_gate_row;
    Mh1PipelineBuffer<Scalar> interaction_row;
    Mh1PipelineBuffer<Scalar> pre_gate_adjoint;
    Mh1PipelineBuffer<Scalar> gated_adjoint;
    Mh1PipelineBuffer<Scalar> interaction_adjoint;
    Mh1PipelineBuffer<Scalar> contracted_adjoint;
    Mh1PipelineBuffer<Scalar> up_input_adjoint;
    Mh1PipelineBuffer<Scalar> density_path_values;
    // The layer-0 sentinel check and the h reverse preparation have
    // independent identities: the check depends on the live h artifact.
    std::uint64_t reverse_h_validated_generation = 0;
    std::uint64_t reverse_h_validated_artifact_generation = 0;
};

using Mh1PipelineLayerWorkspace = Mh1PipelineLayerWorkspaceT<float>;
using Mh1PipelineLayerWorkspaceF64 = Mh1PipelineLayerWorkspaceT<double>;

// One layer's tile-sized stage scratch (Task 2): the forward-recompute set and
// the reverse-adjoint set, each `rows x width` for one tile of the walk's
// fixed receiver grid. Two sets, not one aliased arena, because a tile that
// recomputes the forward and then runs the reverse needs both alive at once
// (design "Two tile scratch sets, not one arena").
//
// Only fields the active node-state policy does not keep resident are sized
// here. A resident field (`field_is_resident` true) stays full-`N` in the
// untiled field set instead and its tile buffer stays empty, so the two sets
// never both hold a copy of one field. `density_path_values` is not part of
// either set: it is the ABI/loader vestige the fused device phase never
// touches, so both modes size it as a single element (the bound pointer must
// be non-null) instead of a node-by-path extent.
template <typename Scalar>
struct Mh1PipelineTileScratchT {
    // The forward-recompute set: the `h` stage's retained tensors and the
    // forward slab rows the reverse replays under `recompute-v1`.
    Mh1PipelineBuffer<Scalar> up;
    Mh1PipelineBuffer<Scalar> pre_gate;
    Mh1PipelineBuffer<Scalar> interaction_output;
    Mh1PipelineBuffer<Scalar> gated;
    Mh1PipelineBuffer<Scalar> skip_block;
    Mh1PipelineBuffer<Scalar> contracted;
    Mh1PipelineBuffer<Scalar> residual_output;
    Mh1PipelineBuffer<Scalar> pre_gate_row;
    Mh1PipelineBuffer<Scalar> interaction_row;
    // The reverse-adjoint set: the descending mirror's tile-sized adjoints.
    // The staged compact graph is receiver-major, so each adjoint is one
    // tile's receiver rows (the whole-module cannot tile these).
    Mh1PipelineBuffer<Scalar> previous_adjoint;
    Mh1PipelineBuffer<Scalar> message_adjoint;
    Mh1PipelineBuffer<Scalar> up_adjoint;
    Mh1PipelineBuffer<Scalar> density_adjoint;
    Mh1PipelineBuffer<Scalar> pre_gate_adjoint;
    Mh1PipelineBuffer<Scalar> gated_adjoint;
    Mh1PipelineBuffer<Scalar> interaction_adjoint;
    Mh1PipelineBuffer<Scalar> contracted_adjoint;
    Mh1PipelineBuffer<Scalar> up_input_adjoint;
};

using Mh1PipelineTileScratch = Mh1PipelineTileScratchT<float>;
using Mh1PipelineTileScratchF64 = Mh1PipelineTileScratchT<double>;

// The forward composition's own scratch (M5 Task 4): the tensors the Python
// walk allocates per evaluation. They are walk memory too, but they are not
// part of the carrier's cross-slot payload — the radial launch's compacted
// edge gather, the up cross-check's probe output, the concatenated
// node-program parameter pack, and the `e` interlude's one-hot attributes.
//
// `ensure_mh1_pipeline_forward_scratch` is growth-only, so a repeated
// evaluation allocates nothing; between calls every data pointer is stable.
template <typename Scalar>
struct Mh1PipelineForwardLayerScratchT {
    // The h probe's `up` output: nodes x up.
    Mh1PipelineBuffer<Scalar> up_probe;
    // The probe validates the artifact/interlude algebra once per admitted
    // bundle generation; subsequent evaluations still execute real h stages.
    std::uint64_t up_validated_generation = 0;
    // The h artifact's per-artifact generation the probe proof was made
    // against. Task 7 bumps it on an artifact swap (with the bundle generation
    // unchanged), which invalidates only this probe; the node-program pack
    // below is model-derived and must not rerun for an artifact swap.
    std::uint64_t up_validated_artifact_generation = 0;
    // The node-program pack the h artifact consumes, concatenated from the
    // packet arenas in the renderer's declared field order.
    Mh1PipelineBuffer<Scalar> linear_parameters;
    std::uint64_t linear_parameters_generation = 0;
};

using Mh1PipelineForwardLayerScratch = Mh1PipelineForwardLayerScratchT<float>;

template <typename Scalar>
struct Mh1PipelineForwardScratchT {
    std::array<Mh1PipelineForwardLayerScratchT<Scalar>,
        mh1_pipeline_layer_capacity> layers;
    // The `e` interlude's one-hot attributes and per-node product elements.
    // The graph's compacted edge geometry, the receiver CSR, and the compact
    // species now live in the walk's device-compacted graph
    // (`Mh1PipelineCompactGraphT`), so the forward composition holds no
    // per-edge gather here.
    Mh1PipelineBuffer<Scalar> attributes;
    Mh1PipelineIndexBuffer product_elements;
    // M2.1: the exported species row for every node, derived once per forward
    // composition from the graph's node types and the workspace's
    // `h0_model_indices`; the h0 forward gather and both h-stage node-program
    // arguments read it.
    Mh1PipelineIndexBuffer node_species;
    // One small device-resident result slot for the composition's numeric
    // validation reductions (an offending node/edge index and its value), so
    // a device build never reads device memory on the host to name a
    // rejection. Host builds use it the same way.
    Mh1PipelineIndexBuffer validation;
    // One 64-bit result word for the validation reductions: the offending
    // (index, value) pair packed into ONE atomic so a race can never pair one
    // edge's index with another edge's value.
    Mh1PipelineBuffer<std::uint64_t> validation_bits;

    std::size_t bytes() const;
    std::size_t mirror_bytes() const;

private:
    template <typename Measure>
    std::size_t measure(Measure measure) const
    {
        std::size_t total = 0;
        const auto add = [&](const auto& buffer) {
            total += measure(buffer);
        };
        for (const auto& layer : layers) {
            add(layer.up_probe);
            add(layer.linear_parameters);
        }
        add(attributes);
        add(product_elements);
        add(node_species);
        add(validation);
        add(validation_bits);
        return total;
    }
};

using Mh1PipelineForwardScratch = Mh1PipelineForwardScratchT<float>;

// The reverse composition's own scratch (M5 Task 5): the reverse chain's
// transposes and the stress reduction are walk memory. The receiver CSR, the
// compact species, and the unit directions are the device-compacted graph's
// rows (`Mh1PipelineCompactGraphT`), which the reverse binds directly;
// descriptor 3 therefore needs no source schedule, no per-edge receiver
// mirror, and no separate unit-direction normalization.
// Growth-only exactly like the forward scratch: a repeated evaluation
// allocates nothing and every data pointer is stable between calls.
template <typename Scalar>
struct Mh1PipelineReverseScratchT {
    // The radial source arm's adjoint wrt the stage's `up` input, and the
    // layer-1 fold's outputs.
    Mh1PipelineBuffer<Scalar> source_adjoint;
    Mh1PipelineBuffer<Scalar> correction;
    Mh1PipelineBuffer<Scalar> previous_seed;
    // True only when the fold contract leaves an input slot without a path;
    // canonical fully covered linear_up contracts avoid the corrective fill.
    bool fold_requires_zero_fill = false;
    // The monolith's 3x3 stress reduction (`reduce_stress`).
    // The monolith's 3x3 stress reduction (`reduce_stress`).
    Mh1PipelineDoubleBuffer stress_tensor;

    std::size_t bytes() const;
    std::size_t mirror_bytes() const;

private:
    template <typename Measure>
    std::size_t measure(Measure measure) const
    {
        std::size_t total = 0;
        const auto add = [&](const auto& buffer) {
            total += measure(buffer);
        };
        add(source_adjoint);
        add(correction);
        add(previous_seed);
        add(stress_tensor);
        return total;
    }
};

using Mh1PipelineReverseScratch = Mh1PipelineReverseScratchT<float>;

// M4.4 5A: the explicit native factored layer-0 route's workspace state.
//
// The route consumes one Task-1 `Mh1L0Tables` owner (FP64, model-static) and
// one shared, grow-only Phi0/dPhi0 buffer plus the launch-space compact-type
// arrays its r0 kernel reads. `requested` records that the caller asked for
// the explicit arm; `unavailable_reason` is the named reason it cannot run
// (absent or invalid preparation, an unsupported precision/build, a gapped
// layer layout, a species outside the table, or unsized scratch). A non-empty
// reason selects the existing legacy route, never a partial factored mix.
// Phi0 is sized once per node capacity and never shrinks, so a larger graph
// followed by a smaller one allocates nothing on the second evaluation.
template <typename Scalar>
struct Mh1PipelineFactoredL0ScratchT {
    // Model-static owner (Task 1). Null when the route was requested but the
    // tables could not be prepared.
    std::shared_ptr<const Mh1L0Tables> tables;
    bool requested = false;
    std::string unavailable_reason;
    // M4.4 5B: the actual layer-0 route the last explicit forward evaluation
    // took on this workspace and the named reason a factored request fell
    // back. The reverse composition consumes this record instead of deciding
    // a route of its own, so a factored forward can never be paired with an
    // unfactored layer-0 reverse (or the reverse).
    std::string forward_route = "legacy";
    std::string forward_route_reason;
    bool forward_route_requested = false;
    bool forward_route_evaluated = false;
    std::size_t forward_route_nodes = 0;
    std::size_t forward_route_edges = 0;
    // Per-level element prefixes per node: `prefix[l]` is the sum over the
    // levels below `l` of rows-per-node (2l+1) times the level width. Phi0
    // uses K0 = T*NB; pre_gate uses the reduced linear_1 level width.
    std::vector<std::size_t> phi0_prefix;
    std::vector<std::size_t> pre_gate_prefix;
    // Grow-only graph scratch. `phi0_capacity_nodes` records the node count
    // the Phi0/dPhi0 buffers were sized for; `neigh_capacity` the edge count
    // the compact-type array was sized for.
    Mh1PipelineBuffer<Scalar> phi0;
    Mh1PipelineBuffer<Scalar> dphi0;
    Mh1PipelineIndexBuffer node_compact_types;
    Mh1PipelineIndexBuffer neigh_compact_types;
    // The factored L0 compact-type mapping is derived once per published
    // compact-row generation, keyed on the compact graph's `row_generation`
    // (never on the species vocabulary and never on a bind-time graph
    // identity). It consumes `h0_model_indices` and the prepared
    // `model_index_to_compact` table; `model_compact_types` is the
    // execution-space copy of that table, and `compact_type_diagnostic` holds
    // the derivation's failure words (node, edge, extent) reported without a
    // per-step host loop or a per-step compact-row mirror.
    Mh1PipelineIndexBuffer model_compact_types;
    Mh1PipelineBuffer<std::uint64_t> compact_type_diagnostic;
    // The type count `model_compact_types` was built for (part of the
    // derivation's input identity).
    std::int32_t compact_type_active_types = 0;
    // The row generation `node_compact_types`/`neigh_compact_types` were
    // derived for; zero means "not derived" (also forced on a table rebind or
    // when either derived array reallocates).
    std::uint64_t compact_type_generation = 0;
    // Report counters: actual derivations and consumed generations.
    std::uint64_t compact_type_builds = 0;
    std::uint64_t compact_type_hits = 0;
    std::size_t phi0_capacity_nodes = 0;
    std::size_t neigh_capacity = 0;
    // SM120/FP32 device route (M4.4 5A finding 1): FP32 execution-space copies
    // of the FP64 prepared radial basis and Q levels, made once when the owner
    // is bound so an evaluation converts and allocates no table. The
    // descriptors and the cuBLAS executor are prepared with them; the host
    // route leaves every field here empty and uses the FP64 owner directly.
    Mh1PipelineFloatBuffer basis_device;
    Mh1PipelineFloatBuffer q_device;
    std::vector<execution::Mh1CublasDescriptor> projection_descriptors;
    // M4.4 5B: the reversed projection's per-level descriptors (the same Q
    // device buffer, read through the executor's narrow transpose entry).
    std::vector<execution::Mh1CublasDescriptor> transpose_descriptors;
    std::shared_ptr<execution::Mh1CublasPhaseExecutor> projection_executor;

    bool device_tables_ready() const
    {
        return basis_device.size() != 0 && q_device.size() != 0
            && !projection_descriptors.empty()
            && projection_executor != nullptr;
    }

    std::size_t phi0_stride() const
    {
        // Elements per node across every level, or 0 before preparation.
        return phi0_prefix.empty() ? 0 : phi0_prefix.back();
    }
    std::size_t pre_gate_stride() const
    {
        return pre_gate_prefix.empty() ? 0 : pre_gate_prefix.back();
    }
};

// Which buffer set one workspace sizes. `untiled` is the release default and
// keeps the historical full-`N` h-stage fields; `tiled` selects the fixed
// per-walk receiver grid and (from Task 2 on) the tile scratch sets instead.
enum class Mh1PipelineTileMode { untiled, tiled };

// A host build has no device memory information and defaults to the
// `recompute-v1` retention policy; a device build defaults to
// `full-retention-v1`, matching the whole-module's `codegen.py` defaults.
constexpr bool mh1_pipeline_workspace_is_host_space()
{
    return std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>;
}

// The Python/selection names of the workspace mode.
const char* mh1_pipeline_tile_mode_name(Mh1PipelineTileMode mode);
Mh1PipelineTileMode mh1_pipeline_tile_mode_from_name(const std::string& name);

// One walk's memory: the payload, the per-layer stage scratch, one arena per
// dynamic packet field, and the forward/reverse compositions' scratch.
// `ensure` is the only allocation point for the carrier; the composition
// scratches have their own growth-only `ensure_mh1_pipeline_*_scratch`.
template <typename Scalar>
struct Mh1PipelineWorkspaceT {
    using scalar_type = Scalar;
    Mh1PipelineTopology topology;
    Mh1PipelineWalkWidths widths;
    // Current graph extents (what the payload carries) and the capacities the
    // buffers were allocated for. Growth only moves the capacities.
    std::size_t num_nodes = 0;
    std::size_t num_edges = 0;
    // Receivers occupy [0,num_nodes). Only radial sources and atom
    // forces also address the suffix of remote feature rows.
    std::size_t num_feature_nodes = 0;
    std::size_t capacity_feature_nodes = 0;
    std::size_t capacity_nodes = 0;
    std::size_t capacity_edges = 0;
    // The buffer set this workspace sizes. The release default is the
    // unchanged untiled route; `tiled` is opt-in per walk.
    Mh1PipelineTileMode tile_mode = Mh1PipelineTileMode::untiled;
    // The node-state retention policy. Host default `recompute-v1`; device
    // default `full-retention-v1` (the whole-module's defaults). Validated on
    // write and frozen once a walk's grid is chosen, like the whole-module's
    // contract identity.
    std::string node_state_policy = mh1_pipeline_workspace_is_host_space()
        ? "recompute-v1" : "full-retention-v1";
    bool node_state_policy_frozen = false;
    // The fixed grid of the current walk: receiver rows
    // `[tile_first, tile_first + tile_rows)`, tiled `tile_count` times.
    // `tile_rows` is 0 in untiled mode.
    std::size_t tile_rows = 0;
    std::size_t tile_first = 0;
    std::size_t tile_count = 0;
    // The node count the current grid was chosen for (0 before any choice).
    // The tiled reverse compares it with its own graph so a re-chosen grid is
    // refused even when the tile count happens to collide.
    std::size_t tile_grid_nodes = 0;
    // The device memory the row policy reads. Zero means "no device memory
    // info"; the policy then falls back to the whole-module's 512-row
    // default. The whole-module records the same pair from `cudaMemGetInfo`;
    // a host caller (a qualification harness) sets it explicitly.
    std::size_t device_free_bytes = 0;
    std::size_t device_total_bytes = 0;
    // The mode and policy the current sizing was made for: a change re-runs
    // `ensure` (growth-only) so a mode or policy switch never leaves the
    // other buffer set sized.
    Mh1PipelineTileMode sized_tile_mode = Mh1PipelineTileMode::untiled;
    std::string sized_node_state_policy = node_state_policy;

    // Live tile bytes for a `rows`-row grid under the active policy: the sum
    // over the two tile scratch sets of `rows x width` elements per field the
    // policy does not keep resident. A resident field is full-`N` in the
    // untiled field set and contributes nothing here; `density_path_values`
    // is neither set's member. Analytic, so the row policy can price every
    // candidate before anything is sized.
    std::size_t tile_bytes_for_rows(std::size_t rows) const;
    // Whether `field` stays resident full-`N` under the active node-state
    // policy (else the tiled path keeps it tile-sized). `layer` is validated
    // against the two-layer contract; an unknown field is refused.
    bool field_is_resident(std::size_t layer, const std::string& field) const;
    // One payload for the whole walk (R3: the walk owns it).
    std::shared_ptr<Mh1PipelineSlotStateT<Scalar>> slot =
        std::make_shared<Mh1PipelineSlotStateT<Scalar>>();
    std::vector<Mh1PipelineLayerWorkspaceT<Scalar>> layer_scratch;
    // Per-layer tile-sized scratch, sized only in tiled mode (Task 2). One
    // record per layer, mirroring `layer_scratch`; every buffer stays empty in
    // untiled mode, so the release route is unchanged.
    std::vector<Mh1PipelineTileScratchT<Scalar>> tile_scratch;
    // One arena per packet dynamic field, addressed by the packet's own
    // field index so the packet build is a single table walk.
    std::array<Mh1PipelineBuffer<Scalar>,
        static_cast<std::size_t>(Mh1PipelineDynamicField::count)>
        parameters;
    // Read-only evaluator tables the packet references (owned by the
    // evaluator, never by the workspace).
    Mh1PipelineReadOnlyTables read_only_tables;
    // The packet storage last handed to `build_mh1_pipeline_packet`; kept so
    // a caller can inspect the exact pointer/element table the packet was
    // built from.
    Mh1PipelinePacketStorage packet_storage;
    // The forward composition's own scratch, sized separately (growth-only).
    Mh1PipelineForwardScratchT<Scalar> forward;
    // The reverse composition's own scratch, sized separately (growth-only).
    Mh1PipelineReverseScratchT<Scalar> reverse;
    // M4.4 5A: the explicit factored layer-0 route's owner and grow-only
    // Phi0/dPhi0 scratch. Untouched unless the caller requests that route.
    Mh1PipelineFactoredL0ScratchT<Scalar> factored_l0;
    // The device-compacted active graph every MH1 stage binds (Task 2). One
    // persistent, candidate-capacity-sized workspace per precision; the
    // evaluator's geometry routes run its count/scan/fill producer once per
    // evaluation and the compositions read it.
    Mh1PipelineCompactGraphT<Scalar> compact;
    // M2.1 layer-0 per-element tables (model-static). The reducer exports one
    // row per exported species; the compositions gather a node's row through
    // `h0_model_indices` (exported row -> model element) and the graph's own
    // node types. Filled once by `fill_mh1_pipeline_h0_tables`, never per
    // evaluation.
    Mh1PipelineBuffer<Scalar> h0_up;
    Mh1PipelineBuffer<Scalar> h0_skip;
    Mh1PipelineBuffer<Scalar> h0_residual;
    Mh1PipelineIndexBuffer h0_model_indices;
    // M2.2 composed model-static tables: the layer-1 `H1_bias[T][C_l0]` the
    // up interlude adds on l = 0 (pipeline precision: it feeds the up GEMM),
    // and the per-species `atomic_energy_shift[T]` the final energy tail adds
    // (already carrying the model scale). The tail accumulates in FP64, so the
    // shift is stored at double precision: rounding it to the pipeline width
    // would bias every node energy by a per-species FP32 constant.
    Mh1PipelineBuffer<Scalar> h1_bias;
    Mh1PipelineBuffer<Scalar> h2_zero_bias;
    Mh1PipelineDoubleBuffer atomic_energy_shift;
    Mh1PipelineDoubleBuffer atomic_energies_mirror;
    std::size_t h0_table_rows = 0;
    std::size_t h0_up_width = 0;
    std::size_t h0_skip_width = 0;
    std::size_t h0_residual_width = 0;
    std::size_t h1_bias_width = 0;


    // Every allocation the workspace owns: the carrier plus the forward and
    // reverse compositions' scratch.
    std::size_t bytes() const
    {
        return carrier_bytes() + forward.bytes() + reverse.bytes();
    }
    // The host mirrors the carrier holds right now: zero until a view or an
    // assignment materialises one, and zero for every view-only table.
    std::size_t mirror_bytes() const
    {
        return measure_carrier(
            [](const auto& buffer) { return buffer.mirror_bytes(); },
            [](const auto&) -> std::size_t { return 0; });
    }
    // The carrier-owned memory only: payload, layer scratch, parameter
    // arenas, model-static tables, factored layer-0 scratch, and the compact
    // graph. The forward/reverse composition scratch is excluded, so the
    // prepare-owned growth metric stays stable while `bytes()` reports the
    // whole workspace.
    std::size_t carrier_bytes() const
    {
        return measure_carrier(
            [](const auto& buffer) { return buffer.bytes(); },
            [](const auto& view) {
                using view_type = std::decay_t<decltype(view)>;
                return static_cast<std::size_t>(view.span())
                    * sizeof(typename view_type::value_type);
            });
    }

private:
    // The carrier's accounting, once: `bytes()`, `carrier_bytes()` and
    // `mirror_bytes()` differ only in the two measures, so one traversal
    // serves all three and the metric cannot drift from the buffer set.
    template <typename BufferMeasure, typename ViewMeasure>
    std::size_t measure_carrier(
        BufferMeasure buffer_measure, ViewMeasure view_measure) const
    {
        std::size_t total = 0;
        const auto add = [&](const auto& buffer) {
            total += buffer_measure(buffer);
        };
        for (const auto& layer : slot->layers) {
            add(layer.embeddings);
            add(layer.messages);
            add(layer.densities);
            add(layer.node_program);
            add(layer.embeddings_adjoint);
            add(layer.messages_adjoint);
            add(layer.densities_adjoint);
            add(layer.node_program_adjoint);
        }
        add(slot->node_embeddings);
        add(slot->node_energies);
        add(slot->node_forces);
        add(slot->directed_forces);
        for (const auto& layer : layer_scratch) {
            add(layer.up);
            add(layer.pre_gate);
            add(layer.interaction_output);
            add(layer.previous_adjoint);
            add(layer.message_adjoint);
            add(layer.up_adjoint);
            add(layer.density_adjoint);
            add(layer.gated);
            add(layer.skip_block);
            add(layer.contracted);
            add(layer.residual_output);
            add(layer.pre_gate_row);
            add(layer.interaction_row);
            add(layer.pre_gate_adjoint);
            add(layer.gated_adjoint);
            add(layer.interaction_adjoint);
            add(layer.contracted_adjoint);
            add(layer.up_input_adjoint);
            add(layer.density_path_values);
        }
        // The tile sets are empty in untiled mode, so they contribute nothing to
        // the unchanged release route.
        for (const auto& tile : tile_scratch) {
            add(tile.up);
            add(tile.pre_gate);
            add(tile.interaction_output);
            add(tile.gated);
            add(tile.skip_block);
            add(tile.contracted);
            add(tile.residual_output);
            add(tile.pre_gate_row);
            add(tile.interaction_row);
            add(tile.previous_adjoint);
            add(tile.message_adjoint);
            add(tile.up_adjoint);
            add(tile.density_adjoint);
            add(tile.pre_gate_adjoint);
            add(tile.gated_adjoint);
            add(tile.interaction_adjoint);
            add(tile.contracted_adjoint);
            add(tile.up_input_adjoint);
        }
        for (const auto& arena : parameters)
            add(arena);
        // The M2.1 layer-0 per-element tables (model-static, exact).
        add(h0_up);
        add(h0_skip);
        add(h0_residual);
        add(h0_model_indices);
        add(h1_bias);
        add(h2_zero_bias);
        add(atomic_energy_shift);
        add(atomic_energies_mirror);
        // The explicit factored layer-0 route's grow-only Phi0/dPhi0 buffers and
        // launch-space compact-type arrays.
        add(factored_l0.phi0);
        add(factored_l0.dphi0);
        add(factored_l0.node_compact_types);
        add(factored_l0.neigh_compact_types);
        add(factored_l0.model_compact_types);
        add(factored_l0.compact_type_diagnostic);
        // The device-compacted graph: one candidate-capacity-sized allocation set.
        // The device-compacted graph's views own no host mirror, so the mirror
        // metric measures them as zero rather than skipping them.
        const auto add_view = [&](const auto& view) {
            total += view_measure(view);
        };
        add_view(compact.receiver_offsets);
        add_view(compact.active_counts);
        add_view(compact.candidate_offsets);
        add_view(compact.compact_index);
        add_view(compact.candidate_of_edge);
        add_view(compact.active_flags);
        add_view(compact.sources);
        add_view(compact.neigh_types);
        add_view(compact.type_offsets);
        add_view(compact.type_counts);
        add_view(compact.type_edges);
        add_view(compact.radius);
        add_view(compact.unit_xyz);
        add_view(compact.harmonics);
        add_view(compact.node_types);
        add_view(compact.global_node_types);
        add_view(compact.global_neigh_types);
        add_view(compact.directed_forces);
        add_view(compact.diagnostic);
        add_view(compact.previous_node_types);
        add_view(compact.previous_sources);
        add_view(compact.previous_neigh_types);
        add_view(compact.previous_active_edges);
        add_view(compact.atom_displacements);
        add_view(compact.zbl_xyz);
        return total;
    }

};

using Mh1PipelineWorkspace = Mh1PipelineWorkspaceT<float>;
using Mh1PipelineWorkspaceF64 = Mh1PipelineWorkspaceT<double>;

// Whether the first `elements` entries of `view` all equal `value`, decided on
// the launch space. The reverse's layer-0 sentinel check and its zero-adjoint
// proof compare whole buffers; streaming those back to the host to compare
// them costs two device-to-host copies of the largest adjoints per session.
// This reads back one scalar instead. NaN never equals itself, so a poisoned
// buffer reports a mismatch.
template <typename View>
bool mh1_pipeline_all_equal(const View& view, const std::size_t elements,
    const typename View::non_const_value_type value)
{
    std::size_t mismatches = 0;
    Kokkos::parallel_reduce("mh1 pipeline all_equal", elements,
        KOKKOS_LAMBDA(const std::size_t index, std::size_t& count) {
            if (view(index) != value)
                ++count;
        }, mismatches);
    Kokkos::fence();
    return mismatches == 0;
}

// The one buffer that carries `layer`'s product-output adjoint, asked by both
// the reverse that consumes it and any consumer seed that accumulates into it.
// The readout seeds the top layer's own record; every descending layer's seed
// is the fold's, which combines the layer-0 record with the layer-1 reverse's
// previous-layer output into `reverse.previous_seed`. A merge that wrote the
// layer record for a folded layer would land where the reverse never reads.
template <typename Scalar>
Mh1PipelineBuffer<Scalar>& mh1_pipeline_layer_output_adjoint(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t layer)
{
    if (layer >= workspace.slot->layers.size())
        throw std::out_of_range(
            "MH-1 layer output adjoint index is outside the walk's layers.");
    if (layer + 1 == workspace.slot->layers.size())
        return workspace.slot->layers[layer].node_program_adjoint;
    return workspace.reverse.previous_seed;
}

// Size every buffer of `workspace` for one admitted topology, the declared
// stage widths, and a graph of `num_nodes` nodes and `num_edges` edges.
//
// Growth policy is realloc-with-capacity: a buffer already at least as large
// as its requirement is left untouched (its data pointer does not move), so
// repeated evaluations on graphs no larger than the first allocate nothing.
// Rejects descriptively when the topology does not declare the two-layer
// contract, a declared width is zero, or an extent overflows.
template <typename Scalar>
void ensure_mh1_pipeline_workspace(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineTopology& topology,
    const Mh1PipelineWalkWidths& widths, std::size_t num_nodes,
    std::size_t num_edges, std::size_t num_feature_nodes = 0);

// The fixed per-walk tile grid (Task 1). Candidates `{1024, 768, 512, 384,
// 256}` descending; `reserve = max(512 MiB, total/20)`; `available` is the
// whole-module's reclaim arithmetic (`impl.tpp:2093-2105`) over the live
// tile bytes (`tile_bytes_for_rows`). Returns the largest candidate that
// fits, `512` when no device memory info is available (`total == 0`, the
// whole-module's default), and throws `std::runtime_error` naming the
// required, available, reserve, free and total bytes when none fits.
template <typename Scalar>
std::size_t select_mh1_pipeline_tile_rows(
    const Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t num_nodes,
    std::size_t device_free_bytes, std::size_t device_total_bytes);

// Start one walk: freeze the node-state policy, choose and fence the tile
// grid (untiled mode leaves it empty), and record the tile count. The grid
// is chosen once per walk so the forward and both reverse compositions use
// identical `[first, rows)` tiles.
template <typename Scalar>
void begin_mh1_pipeline_walk(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t num_nodes);

// Validate `policy` against the four whole-module names and install it. A
// policy that differs from the frozen one is refused with
// `std::logic_error`; the whole-module's `low_memory` rewrite is not copied.
template <typename Scalar>
void set_mh1_pipeline_node_state_policy(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::string& policy);

// The workspace's bytes by buffer name: `l<layer>.scratch.<field>` for the
// untiled set and `l<layer>.tile.fwd.<field>` / `l<layer>.tile.rev.<field>`
// for the tile sets. The tile keys are present in every mode and policy (zero
// when nothing is sized), so a mode comparison never raises `KeyError`.
template <typename Scalar>
std::map<std::string, std::size_t> mh1_pipeline_workspace_byte_report(
    const Mh1PipelineWorkspaceT<Scalar>& workspace);

// Fill one model-static parameter arena and publish it to the launch space.
template <typename Scalar>
void fill_mh1_pipeline_parameter_arena(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1PipelineDynamicField field,
    const std::vector<Scalar>& values);

// Fill the M2.1 layer-0 per-element tables (model-static, sized exactly):
// one `up_width`/`skip_width`/`residual_width`-wide row per exported species
// and the exported row -> model element map. Rejects a zero width, a row
// vector whose size is not a whole number of rows, or a table wider than the
// declared layer-0 scratch it feeds.
template <typename Scalar>
void fill_mh1_pipeline_h0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<Scalar>& up_rows, std::size_t up_width,
    const std::vector<Scalar>& skip_rows, std::size_t skip_width,
    const std::vector<Scalar>& residual_rows, std::size_t residual_width,
    const std::vector<std::int32_t>& model_indices);

// Fill the M2.2 composed model-static tables once: the layer-1
// `H1_bias[T][C_l0]` (the up interlude's l = 0 species bias) and the
// per-species `atomic_energy_shift[T]` (the final tail's scaled atomic
// constant). Both are sized by the workspace's exported species count and
// reject a row vector that is not a whole number of species rows.
template <typename Scalar>
void fill_mh1_pipeline_h1_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const std::vector<Scalar>& h1_bias_rows, std::size_t h1_bias_width,
    const std::vector<double>& atomic_energy_shift);

// M4.4 5A: bind the Task-1 prepared owner to the explicit factored layer-0
// route. Model-static (the basis, Q, and mapping live in the owner); the call
// validates the table's level/layout consistency and derives the per-level
// Phi0/pre_gate prefixes. The Phi0/dPhi0 scratch is sized by the next
// `ensure_mh1_pipeline_workspace` (or by an explicit
// `ensure_mh1_pipeline_factored_l0_scratch`). Rejects a table whose basis,
// Q shapes, or level count are inconsistent.
template <typename Scalar>
void set_mh1_pipeline_factored_l0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1L0Tables tables);
template <typename Scalar>
void set_mh1_pipeline_factored_l0_tables(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    std::shared_ptr<const Mh1L0Tables> tables);

// M4.4 5A: mark the explicit factored layer-0 route requested but unavailable,
// naming why. The forward composition then selects the named legacy route.
template <typename Scalar>
void set_mh1_pipeline_factored_l0_unavailable(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::string reason);

// M4.4 5A: size the factored route's graph scratch. Growth-only: a buffer
// already covering `num_nodes` nodes and `num_edges` candidate edges keeps its
// allocation, so a repeated evaluation allocates nothing. No-op when the
// route was not requested. Rejects an overflow.
template <typename Scalar>
void ensure_mh1_pipeline_factored_l0_scratch(
    Mh1PipelineWorkspaceT<Scalar>& workspace, std::size_t num_nodes,
    std::size_t num_edges);

// The packet for this workspace: validate every arena against the declared
// topology, then run the single packet-field mapping. Rejects descriptively
// when the read-only evaluator tables are unset or an arena is unsized. The
// packet's declared field type follows the workspace's Scalar, so an FP64
// workspace publishes float64 arenas and can never be read as FP32.
template <typename Scalar>
Mh1PipelinePacket build_mh1_pipeline_workspace_packet(
    Mh1PipelineWorkspaceT<Scalar>& workspace);

// Number of bound buffers a workspace holds at its current sizing: the
// payload, the stage scratch, the graph scratch, and the parameter arenas.
// Diagnostics only.
template <typename Scalar>
std::size_t mh1_pipeline_workspace_view_count(
    const Mh1PipelineWorkspaceT<Scalar>& workspace);

// Test-only: fill every dynamic payload buffer with quiet NaN over its whole
// capacity, past the active extent, leaving the model-static tables untouched.
// A walk that reproduces the same result afterwards never reads a buffer's
// previous contents, which is what lets `reset` skip its zero-fill. Two
// buffers sit outside the claim because they are not rewritten per walk: the
// node-program pack, memoized per generation, and the compact graph, produced
// once per evaluation from the caller's geometry route.
template <typename Scalar>
void poison_mh1_pipeline_dynamic_buffers(
    Mh1PipelineWorkspaceT<Scalar>& workspace);

// The seven packet arenas of one layer's node-program pack, in the renderer's
// declared field order (the h artifact's `linear_parameters` layout). The
// concatenation of these arenas in this order reproduces the artifact pack
// bit-identically (M5 Task 3 R2), which is why both the sizing and the fill
// read this one table.
inline constexpr Mh1PipelineDynamicField
    mh1_pipeline_node_program_pack_fields[mh1_pipeline_layer_capacity][7] = {
        {Mh1PipelineDynamicField::layer_0_linear_up,
            Mh1PipelineDynamicField::layer_0_linear_res,
            Mh1PipelineDynamicField::layer_0_skip,
            Mh1PipelineDynamicField::layer_0_linear_1,
            Mh1PipelineDynamicField::layer_0_linear_2,
            Mh1PipelineDynamicField::layer_0_product_linear,
            Mh1PipelineDynamicField::layer_0_normalization_alpha_beta},
        {Mh1PipelineDynamicField::layer_1_linear_up,
            Mh1PipelineDynamicField::layer_1_linear_res,
            Mh1PipelineDynamicField::layer_1_skip,
            Mh1PipelineDynamicField::layer_1_linear_1,
            Mh1PipelineDynamicField::layer_1_linear_2,
            Mh1PipelineDynamicField::layer_1_product_linear,
            Mh1PipelineDynamicField::layer_1_normalization_alpha_beta},
        {Mh1PipelineDynamicField::layer_2_linear_up,
            Mh1PipelineDynamicField::layer_2_linear_res,
            Mh1PipelineDynamicField::layer_2_skip,
            Mh1PipelineDynamicField::layer_2_linear_1,
            Mh1PipelineDynamicField::layer_2_linear_2,
            Mh1PipelineDynamicField::layer_2_product_linear,
            Mh1PipelineDynamicField::layer_2_normalization_alpha_beta},
    };

// Element count of one layer's node-program pack: the concatenation of the
// seven packet arenas in the renderer's declared field order (the h
// artifact's `linear_parameters` layout). Used to size, and to fill, the
// walk's own pack from the packet arenas (M5 Task 3 R2 / Task 4).
std::size_t mh1_pipeline_node_program_pack_elements(
    const Mh1PipelineTopology& topology, std::size_t layer);

// Size the forward composition's scratch (M5 Task 4) for one graph. Growth
// only, like the carrier: a graph no larger than the current capacities
// allocates nothing. `harmonics_extent` is the per-edge harmonic width and
// `attribute_count` the `e` interlude's one-hot width; both are model-static.
// Rejects a zero graph extent or a zero width descriptively.
template <typename Scalar>
void ensure_mh1_pipeline_forward_scratch(
    Mh1PipelineForwardScratchT<Scalar>& scratch,
    const Mh1PipelineTopology& topology, const Mh1PipelineWalkWidths& widths,
    std::size_t num_nodes, std::size_t num_edges,
    std::size_t harmonics_extent, std::size_t attribute_count);

// Size the reverse composition's scratch (M5 Task 5) for one graph. Growth
// only, like the carrier: a graph no larger than the current capacities
// allocates nothing. `message_edge_harmonics` and `message_output` are the
// message interaction's own per-edge harmonic width and per-node output
// width (the reverse proof launch's seed and adjoint extents); both
// model-static. Rejects a zero graph extent or a zero width descriptively.
template <typename Scalar>
void ensure_mh1_pipeline_reverse_scratch(
    Mh1PipelineReverseScratchT<Scalar>& scratch,
    const Mh1PipelineTopology& topology, const Mh1PipelineWalkWidths& widths,
    std::size_t num_nodes, std::size_t num_edges,
    std::size_t message_edge_harmonics, std::size_t message_output);

} // namespace symmetrix::mh1_pipeline
