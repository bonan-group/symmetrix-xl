#include "mh1_pipeline_cursor.hpp"
#include "device_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace symmetrix::mh1_pipeline {

namespace {

using pipeline_state::PipelineComparisonPolicy;
using pipeline_state::PipelineDeterminism;
using pipeline_state::PipelineFieldDType;
using pipeline_state::PipelineFieldView;
using pipeline_state::PipelineMemorySpace;
using pipeline_state::PipelineStateView;

using Checkpoint = Mh1PipelineForwardCheckpoint;

// Task 7: artifact slot indices of the declared modules this cursor repoints.
constexpr std::size_t slot_r0_forward =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::radial, 0, false);
constexpr std::size_t slot_r1_forward =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::radial, 1, false);
constexpr std::size_t slot_h0_forward =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::node_program, 0, false);
constexpr std::size_t slot_h1_forward =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::node_program, 1, false);
constexpr std::size_t slot_readout =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::readout, 0, false);
constexpr std::size_t slot_r0_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::radial, 0, true);
constexpr std::size_t slot_r1_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::radial, 1, true);
constexpr std::size_t slot_h0_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::node_program, 0, true);
constexpr std::size_t slot_h1_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::node_program, 1, true);
constexpr std::size_t slot_m0_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::message, 0, true);
constexpr std::size_t slot_m1_reverse =
    mh1_pipeline_artifact_slot_index(Mh1StageKind::message, 1, true);

// Every transition one artifact serves. The eight superseded slots launch
// nothing, so their coverage is empty. `h1_forward` serves the up interlude,
// the read-only up probe, and the real h launch; `h1_reverse` serves both the
// reverse h launch and the fold launch that shares its artifact.
const std::map<std::string, std::vector<std::string>>&
mh1_artifact_coverage_map()
{
    static const std::map<std::string, std::vector<std::string>> coverage = {
        {"r0_forward", {"r0_forward"}},
        {"c0_forward", {}},
        {"m0_forward", {}},
        {"h0_forward", {"h0_forward"}},
        {"r1_forward", {"r1_forward"}},
        {"c1_forward", {}},
        {"m1_forward", {}},
        {"h1_forward", {"h1_up", "h1_probe", "h1_forward"}},
        {"readout", {"readout"}},
        {"h1_reverse", {"h1_reverse", "fold"}},
        {"m1_reverse", {}},
        {"c1_reverse", {}},
        {"r1_reverse", {"r1_reverse"}},
        {"h0_reverse", {"h0_reverse"}},
        {"m0_reverse", {}},
        {"c0_reverse", {}},
        {"r0_reverse", {"r0_reverse"}},
    };
    return coverage;
}

const std::vector<std::string>& mh1_artifact_coverage(
    const std::string& stage)
{
    const auto& coverage = mh1_artifact_coverage_map();
    const auto found = coverage.find(stage);
    if (found == coverage.end())
        throw std::invalid_argument(
            "unknown MH1 artifact stage '" + stage + "'");
    return found->second;
}

std::size_t mh1_artifact_slot(const std::string& stage)
{
    const auto& slots = mh1_pipeline_artifact_stages();
    for (std::size_t index = 0; index < slots.size(); ++index)
        if (stage == slots[index]->name)
            return index;
    throw std::invalid_argument("unknown MH1 artifact stage '" + stage + "'");
}


// One row per enum value, in execution order. The table is the single
// authority for the name roster; the enum and the array are checked against
// each other below.
constexpr const char* checkpoint_names[] = {
    "initial",
    "begin",
    "embedding",
    "h0_up",
    "h0_route",
    "r0_forward",
    "h0_forward",
    "h1_up",
    "h1_probe",
    "r1_forward",
    "h1_forward",
    "retained_product",
    "readout",
    "energy_tail",
    "forward_complete",
};

static_assert(std::size(checkpoint_names) == 15,
    "the forward checkpoint roster must cover initial plus 14 transitions");

// Index 0 is the `pending` slot, which no name addresses: the table is the
// reverse roster's name authority from `reverse_begin` on, offset by the
// sentinel the enum reserves for the configured-but-not-started handoff.
constexpr const char* reverse_checkpoint_names[] = {
    "forward_complete",
    "reverse_begin",
    "h1_product_seed",
    "h1_reverse",
    "m1_reverse",
    "r1_reverse",
    "fold",
    "h0_product_seed",
    "h0_reverse",
    "m0_reverse",
    "r0_reverse",
    "zbl",
    "node_forces",
    "stress",
    "directed_forces",
    "finished",
};

static_assert(std::size(reverse_checkpoint_names) == 16,
    "the reverse checkpoint roster must cover pending plus 15 transitions");

constexpr std::size_t checkpoint_count() { return std::size(checkpoint_names); }

constexpr bool is_host_execution_space()
{
    return std::is_same_v<typename Kokkos::DefaultExecutionSpace::memory_space,
        Kokkos::HostSpace>;
}

const std::string& build_backend_name()
{
#if defined(KOKKOS_ENABLE_CUDA)
    // The comparison backend names the loaded device's own compute
    // capability, exactly as the bundle admission derives its required
    // request target; sm_120 remains the spelling a Blackwell-class device
    // derives, so the reported backend is unchanged there.
    static const std::string target = [] {
        const auto& device =
            Kokkos::DefaultExecutionSpace().cuda_device_prop();
        return "sm_" + std::to_string(10 * device.major + device.minor);
    }();
#elif defined(KOKKOS_ENABLE_HIP)
    static const std::string target = normalize_hip_agent_target(
        Kokkos::DefaultExecutionSpace().hip_device_prop().gcnArchName)
        .base_isa;
#else
    static const std::string target = "host";
#endif
    return target;
}

// Exact scalar slots. Logical ones (route, projection, `finished`) are
// compare-visible; process-local resource generations are metadata and
// same-session transition-integrity inputs only. The array is shared-owned by
// a captured state so the views it backs stay internally consistent after the
// cursor advances.
enum ForwardStateScalar : std::size_t {
    scalar_route_factored = 0,
    scalar_route_evaluated,
    scalar_route_requested,
    scalar_projection_gemms,
    scalar_projection_backend,
    scalar_l0_pack_generation,
    scalar_l1_pack_generation,
    scalar_h1_probe_generation,
    scalar_h1_artifact_generation,
    scalar_finished,
    scalar_h0_validation_generation,
    scalar_h0_validation_artifact_generation,
    scalar_count,
};

std::int32_t scalar_generation(const std::uint64_t value)
{
    // Generation counters are process-local and tiny; the integer width is the
    // same-session transition-integrity currency. They are never compare-visible
    // logical fields. Clamp so a pathological counter can never wrap into a
    // different exact value.
    constexpr std::uint64_t maximum =
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    return static_cast<std::int32_t>(std::min(value, maximum));
}

std::int32_t projection_backend_code(const std::string& backend)
{
    if (backend == "host-kokkos")
        return 1;
    if (backend == "cublas")
        return 2;
    return 0;
}

// Every forward logical field is deterministic: the forward radial stage is
// one block per receiver, and the h/readout stages have a single writer per
// element, so no forward field is atomic or atomic-dependent. The reverse's
// `source_adjoint` is the cross-block atomic field and belongs to Task 3; it
// is not declared in a forward state view.
void declare_forward_policy(PipelineFieldView& field)
{
    field.determinism = PipelineDeterminism::deterministic;
    // An explicit bitwise declaration on the measured device backend keeps the
    // schema obligation visible even though no forward field is atomic: a
    // later reclassification cannot silently inherit a tolerance.
    field.declared_policies["sm_120"] =
        PipelineComparisonPolicy{0.0, 0.0};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // The sm_120 declaration is the CUDA comparison class the policy lookup
    // resolves; the runtime's own backend name carries the same policy so
    // either side of the binding resolves it. On sm_120 the assignment
    // rewrites an equal value into the same key and changes nothing.
    field.declared_policies[build_backend_name()] =
        field.declared_policies.at("sm_120");
#endif
}

void declare_reverse_policy(PipelineFieldView& field, const bool atomic,
    const bool dependent = false)
{
    field.determinism = atomic ? PipelineDeterminism::atomic
        : dependent ? PipelineDeterminism::atomic_dependent
                    : PipelineDeterminism::deterministic;
    const auto policy = atomic || dependent
        ? PipelineComparisonPolicy{1.0e-4, 1.0e-3}
        : PipelineComparisonPolicy{0.0, 0.0};
    field.declared_policies["sm_120"] = policy;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    field.declared_policies[build_backend_name()] = policy;
#endif
}

void add_buffer_field(PipelineStateView& view, const std::string& name,
    const PipelineFieldView& field)
{
    view.fields.emplace(name, field);
}

template <typename Scalar>
void add_forward_buffer_field(PipelineStateView& view, const std::string& name,
    Mh1PipelineBuffer<Scalar>& buffer, std::vector<std::int64_t> shape,
    const std::int64_t active, const bool valid,
    std::string partial_validity = {})
{
    std::int64_t shape_elements = 1;
    for (const std::int64_t dimension : shape)
        shape_elements *= dimension;
    PipelineFieldView field;
    field.name = name;
    field.dtype = std::is_same_v<Scalar, double>
        ? PipelineFieldDType::float64 : PipelineFieldDType::float32;
    field.space = is_host_execution_space() ? PipelineMemorySpace::host
                                            : PipelineMemorySpace::device;
    field.shape = std::move(shape);
    // Capacity is retention, never validity; the active extent is the graph
    // extent (never the capacity tail).
    field.active_elements = active;
    field.capacity_elements = std::max(
        static_cast<std::int64_t>(buffer.size()), shape_elements);
    field.data = buffer.size() == 0 ? nullptr : buffer.device_data();
    field.valid = valid;
    field.partial_validity = std::move(partial_validity);
    declare_forward_policy(field);
    add_buffer_field(view, name, field);
}

template <typename Scalar>
void add_reverse_buffer_field(PipelineStateView& view, const std::string& name,
    Mh1PipelineBuffer<Scalar>& buffer, std::vector<std::int64_t> shape,
    const std::int64_t active, const bool valid, const bool atomic = false,
    const bool dependent = false, std::string partial_validity = {})
{
    if (buffer.size() == 0)
        shape = {0};
    add_forward_buffer_field(view, name, buffer, std::move(shape),
        buffer.size() == 0 ? 0 : active, valid, std::move(partial_validity));
    declare_reverse_policy(view.fields.at(name), atomic, dependent);
}

void add_exact_scalar_field(PipelineStateView& view, const std::string& name,
    const std::int32_t* data, const bool valid)
{
    PipelineFieldView field;
    field.name = name;
    field.dtype = PipelineFieldDType::int32;
    // Route scalars and process-local generation metadata are host-resident
    // bookkeeping on both builds; the buffers stay in the launch space.
    field.space = PipelineMemorySpace::host;
    field.shape = {1};
    field.active_elements = 1;
    field.capacity_elements = 1;
    field.data = data;
    field.valid = valid;
    field.exact = true;
    declare_forward_policy(field);
    add_buffer_field(view, name, field);
}

template <typename Scalar>
void add_reverse_state_fields(PipelineStateView& view,
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineReverseCheckpoint checkpoint,
    std::array<std::int32_t, scalar_count>& scalars,
    const bool include_generation_metadata)
{
    using ReverseCheckpoint = Mh1PipelineReverseCheckpoint;
    const auto reached = [checkpoint](const ReverseCheckpoint target) {
        return static_cast<int>(checkpoint) >= static_cast<int>(target);
    };
    auto& payload = *workspace.slot;
    const auto nodes = static_cast<std::int64_t>(workspace.num_nodes);
    const auto edges = static_cast<std::int64_t>(workspace.num_edges);
    const bool factored = workspace.factored_l0.forward_route == "factored";
    view.checkpoint = mh1_pipeline_reverse_checkpoint_name(checkpoint);

    scalars[scalar_finished] = reached(ReverseCheckpoint::finished) ? 1 : 0;
    add_exact_scalar_field(view, "finished", &scalars[scalar_finished],
        reached(ReverseCheckpoint::finished));
    const auto add_memo = [&view, &scalars, include_generation_metadata](
                              const std::string& name,
                              const std::size_t slot,
                              const std::uint64_t generation) {
        scalars[slot] = scalar_generation(generation);
        // Raw resource generations stay same-session integrity metadata: they
        // are reduced by `field_signatures()`, never compared as logical state.
        if (include_generation_metadata)
            add_exact_scalar_field(view, name, &scalars[slot], true);
    };
    add_memo("reverse.h0_validation_generation",
        scalar_h0_validation_generation,
        workspace.layer_scratch[0].reverse_h_validated_generation);
    add_memo("reverse.h0_validation_artifact_generation",
        scalar_h0_validation_artifact_generation,
        workspace.layer_scratch[0].reverse_h_validated_artifact_generation);

    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const auto h_checkpoint = layer == 0 ? ReverseCheckpoint::h0_reverse
                                             : ReverseCheckpoint::h1_reverse;
        const bool h_valid = reached(h_checkpoint);
        const bool sentinel = layer == 0;
        const bool h_dependent = layer == 0;
        const auto& width = workspace.widths.layers[layer];
        const auto layer_input = static_cast<std::int64_t>(width.layer_input);
        const auto up = static_cast<std::int64_t>(width.up);
        const auto messages = static_cast<std::int64_t>(width.messages);
        const auto pre_gate = static_cast<std::int64_t>(width.pre_gate);
        auto& scratch = workspace.layer_scratch[layer];
        const std::string prefix = "l" + std::to_string(layer) + ".";
        add_reverse_buffer_field(view, prefix + "previous_adjoint",
            scratch.previous_adjoint, {nodes, layer_input},
            nodes * layer_input, h_valid && !sentinel, false, h_dependent,
            sentinel ? "sentinel_unwritten" : "");
        add_reverse_buffer_field(view, prefix + "up_adjoint", scratch.up_adjoint,
            {nodes, up}, nodes * up, h_valid && !sentinel, false, h_dependent,
            sentinel ? "sentinel_unwritten" : "");
        const bool message_sentinel = sentinel && factored;
        add_reverse_buffer_field(view, prefix + "message_adjoint",
            scratch.message_adjoint, {nodes, messages},
            nodes * messages, h_valid && !message_sentinel, false, h_dependent,
            message_sentinel ? "sentinel_unwritten" : "");
        add_reverse_buffer_field(view, prefix + "density_adjoint",
            scratch.density_adjoint, {nodes}, nodes, h_valid, false, h_dependent);
        add_reverse_buffer_field(view, prefix + "pre_gate_adjoint",
            scratch.pre_gate_adjoint, {nodes, pre_gate},
            nodes * pre_gate, h_valid, false, h_dependent);
    }

    const bool source_layer_zero = !factored
        && reached(ReverseCheckpoint::r0_reverse);
    const std::size_t source_layer = source_layer_zero ? 0 : 1;
    const auto source_width = static_cast<std::int64_t>(
        workspace.widths.layers[source_layer].up);
    add_reverse_buffer_field(view, "reverse.source_adjoint",
        workspace.reverse.source_adjoint, {nodes, source_width},
        nodes * source_width, reached(ReverseCheckpoint::r1_reverse), true);
    const auto fold_width = static_cast<std::int64_t>(
        workspace.widths.layers[0].layer_input);
    add_reverse_buffer_field(view, "reverse.correction",
        workspace.reverse.correction, {nodes, fold_width}, nodes * fold_width,
        reached(ReverseCheckpoint::fold), false, true);
    add_reverse_buffer_field(view, "reverse.previous_seed",
        workspace.reverse.previous_seed, {nodes, fold_width},
        nodes * fold_width, reached(ReverseCheckpoint::fold), false, true);
    auto& factored_record = workspace.factored_l0;
    const std::int64_t phi0_width = factored_record.phi0_capacity_nodes == 0
        ? 0
        : static_cast<std::int64_t>(factored_record.dphi0.size()
              / factored_record.phi0_capacity_nodes);
    add_reverse_buffer_field(view, "factored.dphi0", factored_record.dphi0,
        {nodes, phi0_width}, nodes * phi0_width,
        factored && reached(ReverseCheckpoint::r0_reverse), false, true);
    add_reverse_buffer_field(view, "node_forces", payload.node_forces,
        {nodes, 3}, 3 * nodes, reached(ReverseCheckpoint::node_forces), true);
    add_reverse_buffer_field(view, "stress", workspace.reverse.stress_tensor,
        {3, 3}, 9, reached(ReverseCheckpoint::stress), true);
    add_reverse_buffer_field(view, "directed_forces", payload.directed_forces,
        {edges, 3}, 3 * edges, reached(ReverseCheckpoint::directed_forces),
        false, true);
}

template <typename Value>
Kokkos::View<Value*> upload_cursor_mirror(const std::vector<Value>& values)
{
    Kokkos::View<Value*> device("mh1 forward cursor mirror", values.size());
    if (!values.empty()) {
        const Kokkos::View<const Value*, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>
            host(values.data(), values.size());
        Kokkos::deep_copy(device, host);
    }
    return device;
}

// Point a storage-backed plan's tables at the owning storage (and leave the
// device fields null on a host build).
template <typename Scalar>
void bind_storage_plan_views(Mh1PipelineCursorStorageT<Scalar>& storage,
    Mh1PipelineForwardPlanT<Scalar>& plan)
{
    auto& graph = plan.graph;
    graph.num_nodes = storage.node_types.size();
    graph.num_edges = storage.sources.size();
    graph.node_types = storage.node_types.empty()
        ? nullptr : storage.node_types.data();
    graph.neigh_types = storage.neigh_types.empty()
        ? nullptr : storage.neigh_types.data();
    graph.num_neigh = storage.num_neigh.empty()
        ? nullptr : storage.num_neigh.data();
    graph.sources = storage.sources.empty() ? nullptr : storage.sources.data();
    graph.radius = storage.radius.empty() ? nullptr : storage.radius.data();
    graph.harmonics = storage.harmonics.empty()
        ? nullptr : storage.harmonics.data();
    graph.harmonics_extent = storage.harmonics_extent;
    graph.candidate_edges = storage.candidate_sources.size();
    graph.candidate_sources = storage.candidate_sources.empty()
        ? nullptr : storage.candidate_sources.data();
    graph.candidate_num_neigh = storage.candidate_num_neigh.empty()
        ? nullptr : storage.candidate_num_neigh.data();
    graph.candidate_neigh_types = storage.candidate_neigh_types.empty()
        ? nullptr : storage.candidate_neigh_types.data();
    graph.positions = storage.positions.empty()
        ? nullptr : storage.positions.data();
    graph.reference_positions = storage.reference_positions.empty()
        ? nullptr : storage.reference_positions.data();
    graph.reference_xyz = storage.reference_xyz.empty()
        ? nullptr : storage.reference_xyz.data();
    graph.cell = storage.cell.empty() ? nullptr : storage.cell.data();
    graph.inverse_cell = storage.inverse_cell.empty()
        ? nullptr : storage.inverse_cell.data();
    graph.pbc = storage.pbc.empty() ? nullptr : storage.pbc.data();
    graph.device = nullptr;
    graph.compact_prepared = false;

    auto& embedding = plan.embedding;
    embedding.num_attributes = storage.embedding_model_indices.size();
    // `num_instructions` is the instruction ROW count (the artifact's
    // instruction count), never the flattened n x 6 table length: the `e`
    // linear indexes `instructions + index * 6` once per row.
    if (storage.embedding_instructions.size()
        != storage.embedding_instruction_rows * 6)
        throw std::invalid_argument(
            "mh1 forward cursor: the embedding instruction table must hold "
            "six columns per instruction row");
    embedding.num_instructions = storage.embedding_instruction_rows;
    embedding.output_dimension = storage.embedding_output_mask.size();
    embedding.model_indices = storage.embedding_model_indices.empty()
        ? nullptr : storage.embedding_model_indices.data();
    embedding.instructions = storage.embedding_instructions.empty()
        ? nullptr : storage.embedding_instructions.data();
    embedding.path_weights = storage.embedding_path_weights.empty()
        ? nullptr : storage.embedding_path_weights.data();
    embedding.weights = storage.embedding_weights.empty()
        ? nullptr : storage.embedding_weights.data();
    embedding.output_mask = storage.embedding_output_mask.empty()
        ? nullptr : storage.embedding_output_mask.data();
    embedding.device = nullptr;

    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        auto& table = plan.tables[layer];
        table.spline.coefficients = storage.spline_coefficients[layer].empty()
            ? nullptr : storage.spline_coefficients[layer].data();
        table.spline.edge_types = storage.edge_types[layer];
        table.spline.intervals = storage.intervals[layer];
        table.spline.functions = storage.functions[layer];
        table.spline.h = storage.h[layer];
        table.spline.x0 = storage.x0[layer];
        table.global_types = storage.global_types[layer].empty()
            ? nullptr : storage.global_types[layer].data();
        table.global_type_count = storage.global_types[layer].size();
        table.output_mask = storage.output_mask[layer].empty()
            ? nullptr : storage.output_mask[layer].data();
        table.output_mask_dimension = storage.output_mask[layer].size();
        table.device = nullptr;
        table.device_spline = nullptr;
        // Route selection stays the caller's request; a storage plan does not
        // decide it.
    }
}

// The production geometry routes retain the candidate topology and reference
// geometry together; the explicit-geometry qualification harness carries
// neither. Forward and reverse preparation both discriminate on this, never on
// `compact_prepared` (the device explicit path also sets that flag).
template <typename Scalar>
bool has_retained_candidate_topology(
    const Mh1PipelineForwardPlanT<Scalar>& plan)
{
    if (plan.storage == nullptr
        || !plan.storage->retained_candidate_topology)
        return false;
    const auto& graph = plan.graph;
    const bool candidate_arrays_available = graph.candidate_edges == 0
        || (graph.candidate_sources != nullptr
            && graph.candidate_num_neigh != nullptr
            && graph.candidate_neigh_types != nullptr);
    return candidate_arrays_available && graph.candidate_num_neigh != nullptr
        && graph.positions != nullptr && graph.reference_positions != nullptr
        && (graph.candidate_edges == 0 || graph.reference_xyz != nullptr)
        && graph.cell != nullptr && graph.inverse_cell != nullptr
        && graph.pbc != nullptr;
}

} // namespace

const char* mh1_pipeline_forward_checkpoint_name(
    const Mh1PipelineForwardCheckpoint checkpoint) noexcept
{
    const auto index = static_cast<std::size_t>(checkpoint);
    return index < checkpoint_count() ? checkpoint_names[index] : "unknown";
}

int mh1_pipeline_forward_checkpoint_index(const std::string& name) noexcept
{
    for (std::size_t index = 0; index < checkpoint_count(); ++index)
        if (name == checkpoint_names[index])
            return static_cast<int>(index);
    return -1;
}

int mh1_pipeline_reverse_checkpoint_index(const std::string& name) noexcept
{
    for (std::size_t index = 1; index < std::size(reverse_checkpoint_names);
        ++index)
        if (name == reverse_checkpoint_names[index])
            return static_cast<int>(index);
    return -1;
}

const char* mh1_pipeline_reverse_checkpoint_name(
    const Mh1PipelineReverseCheckpoint checkpoint) noexcept
{
    const auto index = static_cast<std::size_t>(checkpoint);
    return index < std::size(reverse_checkpoint_names)
        ? reverse_checkpoint_names[index] : "unknown";
}

std::vector<std::string> mh1_pipeline_forward_checkpoints()
{
    std::vector<std::string> names;
    names.reserve(mh1_pipeline_forward_step_count);
    for (std::size_t index = 1; index < checkpoint_count(); ++index)
        names.emplace_back(checkpoint_names[index]);
    return names;
}

std::vector<std::string> mh1_pipeline_forward_superseded_slots()
{
    std::vector<std::string> names;
    for (const auto& slot : mh1_pipeline_sequence) {
        if (!slot.artifact || slot.reverse
            || slot.liveness != Mh1SlotLiveness::superseded)
            continue;
        names.emplace_back(slot.name);
    }
    return names;
}

template <typename Scalar>
Mh1PipelineForwardPlanT<Scalar> make_mh1_pipeline_forward_plan(
    const Mh1PipelineForwardGraphT<Scalar>& graph,
    const Mh1PipelineForwardEmbeddingProgramT<Scalar>& embedding,
    const Mh1PipelineForwardLayerTablesT<Scalar>* tables)
{
    Mh1PipelineForwardPlanT<Scalar> plan;
    plan.graph = graph;
    plan.embedding = embedding;
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer)
        plan.tables[layer] = tables[layer];
    return plan;
}

template <typename Scalar>
void prepare_mh1_pipeline_forward_plan(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    Mh1PipelineForwardPlanT<Scalar>& plan)
{
    if (plan.storage == nullptr)
        throw std::invalid_argument(
            "mh1 forward cursor: a storage-backed plan needs its owner");
    auto& storage = *plan.storage;
    bind_storage_plan_views(storage, plan);
    auto& graph = plan.graph;
    if constexpr (is_host_execution_space()) {
        const bool has_candidate_topology =
            has_retained_candidate_topology(plan);
        if (!has_candidate_topology) {
            // The explicit-geometry qualification harness still reaches this
            // entry without the retained candidate topology; it keeps the
            // composition's own explicit compaction path.
            return;
        }
        // A host build with the retained candidate topology prepares the
        // compact stream exactly like a geometry update: the retained
        // candidate topology plus the current reference geometry, in
        // positions mode, so a prepared session and an updated session run
        // the same producer over the same inputs.
        Mh1PipelineCompactTopologyT<Scalar> topology;
        topology.num_nodes = graph.num_nodes;
        topology.capacity = graph.candidate_edges;
        topology.node_types = graph.node_types;
        topology.num_neigh = graph.candidate_num_neigh;
        topology.sources = graph.candidate_sources;
        topology.neigh_types = graph.candidate_neigh_types;
        topology.global_types = plan.tables[0].global_types;
        topology.global_type_count = plan.tables[0].global_type_count;
        topology.cutoff = workspace.read_only_tables.cutoff;
        Mh1PipelineCompactGeometryT<Scalar> geometry;
        geometry.mode = Mh1PipelineCompactMode::positions;
        geometry.positions = graph.positions;
        geometry.reference_positions = graph.reference_positions;
        geometry.reference_xyz = graph.reference_xyz;
        geometry.cell = graph.cell;
        geometry.inverse_cell = graph.inverse_cell;
        geometry.pbc = graph.pbc;
        workspace.compact.ensure(
            graph.num_nodes, graph.candidate_edges, graph.harmonics_extent,
            topology.global_type_count);
        compact_mh1_pipeline_graph(workspace.compact, topology, geometry,
            true);
        graph.compact_prepared = true;
        // The compact stream is the sole geometry and harmonics source: the
        // production graph carries no dual-path pointers (spec 3.2). The
        // explicit-geometry qualification harness above keeps its own.
        graph.radius = nullptr;
        graph.harmonics = nullptr;
        // The graph and workspace keep the candidate edge extent: the
        // reverse publication and the payload's directed-force rows are
        // candidate-indexed, and the factored scratch is sized against
        // `graph.num_edges`. The compact stream's own offsets carry the
        // active prefix every stage actually walks.
        ensure_mh1_pipeline_factored_l0_scratch(
            workspace, graph.num_nodes, graph.num_edges);
        return;
    } else {
        auto& mirrors = storage.mirrors;
        mirrors.node_types = upload_cursor_mirror(storage.node_types);
        mirrors.neigh_types = upload_cursor_mirror(storage.neigh_types);
        mirrors.num_neigh = upload_cursor_mirror(storage.num_neigh);
        mirrors.sources = upload_cursor_mirror(storage.sources);
        mirrors.radius = upload_cursor_mirror(storage.radius);
        mirrors.harmonics = upload_cursor_mirror(storage.harmonics);
        mirrors.candidate_sources =
            upload_cursor_mirror(storage.candidate_sources);
        mirrors.candidate_num_neigh =
            upload_cursor_mirror(storage.candidate_num_neigh);
        mirrors.candidate_neigh_types =
            upload_cursor_mirror(storage.candidate_neigh_types);
        mirrors.positions = upload_cursor_mirror(storage.positions);
        mirrors.reference_positions =
            upload_cursor_mirror(storage.reference_positions);
        mirrors.reference_xyz =
            upload_cursor_mirror(storage.reference_xyz);
        mirrors.cell = upload_cursor_mirror(storage.cell);
        mirrors.inverse_cell = upload_cursor_mirror(storage.inverse_cell);
        mirrors.pbc = upload_cursor_mirror(storage.pbc);
        mirrors.embedding_model_indices =
            upload_cursor_mirror(storage.embedding_model_indices);
        mirrors.embedding_instructions =
            upload_cursor_mirror(storage.embedding_instructions);
        mirrors.embedding_path_weights =
            upload_cursor_mirror(storage.embedding_path_weights);
        mirrors.embedding_weights =
            upload_cursor_mirror(storage.embedding_weights);
        mirrors.embedding_output_mask =
            upload_cursor_mirror(storage.embedding_output_mask);
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count;
             ++layer) {
            mirrors.spline_coefficients[layer] =
                upload_cursor_mirror(storage.spline_coefficients[layer]);
            mirrors.global_types[layer] =
                upload_cursor_mirror(storage.global_types[layer]);
            mirrors.output_mask[layer] =
                upload_cursor_mirror(storage.output_mask[layer]);
            auto& table = mirrors.tables[layer];
            table.spline_coefficients =
                mirrors.spline_coefficients[layer].data();
            table.global_types = mirrors.global_types[layer].data();
            table.output_mask = mirrors.output_mask[layer].data();
            mirrors.splines[layer].coefficients = table.spline_coefficients;
            plan.tables[layer].device = &table;
            plan.tables[layer].device_spline = &mirrors.splines[layer];
        }
        auto& graph = plan.graph;
        mirrors.graph.node_types =
            graph.node_types == nullptr ? nullptr : mirrors.node_types.data();
        mirrors.graph.neigh_types = graph.neigh_types == nullptr
            ? nullptr : mirrors.neigh_types.data();
        mirrors.graph.num_neigh =
            graph.num_neigh == nullptr ? nullptr : mirrors.num_neigh.data();
        mirrors.graph.sources =
            graph.sources == nullptr ? nullptr : mirrors.sources.data();
        mirrors.graph.radius =
            graph.radius == nullptr ? nullptr : mirrors.radius.data();
        mirrors.graph.harmonics = graph.harmonics == nullptr
            ? nullptr : mirrors.harmonics.data();
        mirrors.graph.candidate_sources = graph.candidate_sources == nullptr
            ? nullptr : mirrors.candidate_sources.data();
        mirrors.graph.candidate_num_neigh = graph.candidate_num_neigh == nullptr
            ? nullptr : mirrors.candidate_num_neigh.data();
        mirrors.graph.candidate_neigh_types = graph.candidate_neigh_types == nullptr
            ? nullptr : mirrors.candidate_neigh_types.data();
        graph.positions = graph.positions == nullptr
            ? nullptr : mirrors.positions.data();
        graph.reference_positions = graph.reference_positions == nullptr
            ? nullptr : mirrors.reference_positions.data();
        graph.reference_xyz = graph.reference_xyz == nullptr
            ? nullptr : mirrors.reference_xyz.data();
        graph.cell = graph.cell == nullptr
            ? nullptr : mirrors.cell.data();
        graph.inverse_cell = graph.inverse_cell == nullptr
            ? nullptr : mirrors.inverse_cell.data();
        graph.pbc = graph.pbc == nullptr ? nullptr : mirrors.pbc.data();
        graph.device = &mirrors.graph;

        auto& embedding = plan.embedding;
        mirrors.embedding.model_indices = embedding.model_indices == nullptr
            ? nullptr : mirrors.embedding_model_indices.data();
        mirrors.embedding.instructions = embedding.instructions == nullptr
            ? nullptr : mirrors.embedding_instructions.data();
        mirrors.embedding.path_weights = embedding.path_weights == nullptr
            ? nullptr : mirrors.embedding_path_weights.data();
        mirrors.embedding.weights = embedding.weights == nullptr
            ? nullptr : mirrors.embedding_weights.data();
        mirrors.embedding.output_mask = embedding.output_mask == nullptr
            ? nullptr : mirrors.embedding_output_mask.data();
        embedding.device = &mirrors.embedding;

        // A production device plan carries the retained candidate topology
        // exactly like the host branch: compact the current geometry in
        // positions mode and keep the dual-path geometry pointers null. The
        // explicit-geometry qualification path hands the composition the
        // caller's qualified radius and harmonics tables instead.
        const bool has_candidate_topology =
            has_retained_candidate_topology(plan);
        if (has_candidate_topology) {
            Mh1PipelineCompactTopologyT<Scalar> topology;
            topology.num_nodes = graph.num_nodes;
            topology.capacity = graph.candidate_edges;
            topology.node_types = mirrors.graph.node_types;
            topology.num_neigh = mirrors.graph.candidate_num_neigh;
            topology.sources = mirrors.graph.candidate_sources;
            topology.neigh_types = mirrors.graph.candidate_neigh_types;
            topology.global_types = mirrors.tables[0].global_types;
            topology.global_type_count = storage.global_types[0].size();
            topology.cutoff = workspace.read_only_tables.cutoff;
            Mh1PipelineCompactGeometryT<Scalar> geometry;
            geometry.mode = Mh1PipelineCompactMode::positions;
            geometry.positions = graph.positions;
            geometry.reference_positions = graph.reference_positions;
            geometry.reference_xyz = graph.reference_xyz;
            geometry.cell = graph.cell;
            geometry.inverse_cell = graph.inverse_cell;
            geometry.pbc = graph.pbc;
            workspace.compact.ensure(graph.num_nodes, graph.candidate_edges,
                graph.harmonics_extent, topology.global_type_count);
            compact_mh1_pipeline_graph(
                workspace.compact, topology, geometry, true);
            graph.compact_prepared = true;
            graph.radius = nullptr;
            graph.harmonics = nullptr;
            mirrors.graph.radius = nullptr;
            mirrors.graph.harmonics = nullptr;
            ensure_mh1_pipeline_factored_l0_scratch(
                workspace, graph.num_nodes, graph.num_edges);
        } else {
            Mh1PipelineCompactTopologyT<Scalar> topology;
            topology.num_nodes = graph.num_nodes;
            topology.capacity = graph.num_edges;
            topology.node_types = mirrors.graph.node_types;
            topology.num_neigh = mirrors.graph.num_neigh;
            topology.sources = graph.num_edges > 0
                ? mirrors.graph.sources : nullptr;
            topology.neigh_types = graph.num_edges > 0
                ? mirrors.graph.neigh_types : nullptr;
            topology.global_types = mirrors.tables[0].global_types;
            topology.global_type_count = storage.global_types[0].size();
            topology.cutoff = workspace.read_only_tables.cutoff;
            Mh1PipelineCompactGeometryT<Scalar> geometry;
            geometry.mode = Mh1PipelineCompactMode::explicit_geometry;
            geometry.radius = graph.num_edges > 0
                ? mirrors.graph.radius : nullptr;
            geometry.xyz = nullptr;
            geometry.harmonics = mirrors.graph.harmonics;
            compact_mh1_pipeline_graph(
                workspace.compact, topology, geometry, true);
            graph.compact_prepared = true;
        }
    }
}

template <typename Scalar>
Mh1PipelineReversePlanT<Scalar> make_mh1_pipeline_reverse_plan(
    const Mh1PipelineReverseGraphT<Scalar>& graph,
    const Mh1PipelineReverseLayerTablesT<Scalar>* tables,
    const Mh1PipelineReverseLinearT<Scalar>& fold, const double volume)
{
    Mh1PipelineReversePlanT<Scalar> plan;
    plan.graph = graph;
    std::copy(tables, tables + mh1_pipeline_layer_count, plan.tables.begin());
    plan.fold = fold;
    plan.volume = volume;
    return plan;
}

template <typename Scalar>
void prepare_mh1_pipeline_reverse_plan(
    Mh1PipelineWorkspaceT<Scalar>& workspace,
    const Mh1PipelineForwardPlanT<Scalar>& forward,
    Mh1PipelineReversePlanT<Scalar>& plan)
{
    (void)workspace;
    if (!forward.storage || !plan.storage)
        throw std::invalid_argument(
            "mh1 reverse cursor: persistent reverse preparation needs the "
            "forward and reverse storage owners");
    auto& storage = *plan.storage;
    storage.forward = forward.storage;
    // The compact stream is the sole geometry and harmonics source for a
    // production reverse graph too (spec 3.2); only the explicit-geometry
    // qualification path carries the caller's arrays. Discriminate on the
    // retained candidate topology, never on `compact_prepared`: the device
    // explicit path also prepares a compact stream.
    const bool production_geometry = has_retained_candidate_topology(forward);
    plan.graph.num_nodes = forward.graph.num_nodes;
    plan.graph.num_edges = forward.graph.num_edges;
    plan.graph.node_types = forward.graph.node_types;
    plan.graph.neigh_types = forward.graph.neigh_types;
    plan.graph.num_neigh = forward.graph.num_neigh;
    plan.graph.sources = forward.graph.sources;
    plan.graph.radius =
        production_geometry ? nullptr : forward.graph.radius;
    plan.graph.xyz =
        production_geometry ? nullptr : storage.xyz.data();
    plan.graph.harmonics =
        production_geometry ? nullptr : forward.graph.harmonics;
    plan.graph.harmonics_extent = forward.graph.harmonics_extent;
    plan.graph.factored_requested = forward.tables[0].factored_requested;
    plan.graph.compact_prepared = forward.graph.compact_prepared;
    plan.tables = storage.tables;
    plan.fold = storage.fold;
    plan.fold.instructions = storage.fold_instructions.data();
    plan.fold.path_weights = storage.fold_path_weights.data();
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        auto& table = plan.tables[layer];
        table.stage = forward.tables[layer];
        table.prepared_reverse_weights =
            storage.prepared_reverse_weights[layer].data();
        table.prepared_reverse_weights_count =
            storage.prepared_reverse_weights[layer].size();
    }
    if constexpr (!is_host_execution_space()) {
        storage.xyz_mirror = upload_cursor_mirror(storage.xyz);
        const auto* forward_device = forward.graph.device;
        if (forward_device == nullptr)
            throw std::invalid_argument(
                "mh1 reverse cursor: the forward device graph is not prepared");
        storage.graph_device.node_types = forward_device->node_types;
        storage.graph_device.neigh_types = forward_device->neigh_types;
        storage.graph_device.num_neigh = forward_device->num_neigh;
        storage.graph_device.sources = forward_device->sources;
        storage.graph_device.radius = forward_device->radius;
        storage.graph_device.xyz = plan.graph.xyz == nullptr
            ? nullptr : storage.xyz_mirror.data();
        storage.graph_device.harmonics = forward_device->harmonics;
        plan.graph.device = &storage.graph_device;
        // Forward-only compaction has harmonics but no displacement input.
        // Fill the existing compact unit rows in place for the reverse edge
        // arm and virial; do not recompact topology or replace harmonics. A
        // production graph already had the positions producer emit them, so
        // the fill runs only on the explicit-geometry qualification path.
        if (!production_geometry) {
            auto& compact = workspace.compact;
            const auto candidate_of_edge = compact.candidate_of_edge;
            const auto offsets = compact.receiver_offsets;
            const auto active_nodes = compact.evaluated_num_nodes;
            const auto unit_xyz = compact.unit_xyz;
            const auto radius = compact.radius;
            const auto* xyz = storage.graph_device.xyz;
            Kokkos::parallel_for("mh1 reverse cursor compact unit geometry",
                compact.capacity, KOKKOS_LAMBDA(const std::size_t edge) {
                    if (edge >= static_cast<std::size_t>(offsets(active_nodes)))
                        return;
                    const auto candidate = static_cast<std::size_t>(
                        candidate_of_edge(edge));
                    const double length = radius(edge);
                    for (std::size_t component = 0; component < 3; ++component)
                        unit_xyz(3 * edge + component) = static_cast<Scalar>(
                            xyz[3 * candidate + component] / length);
                });
        }
        if (plan.fold.num_paths > 0) {
            storage.fold_instruction_mirror =
                upload_cursor_mirror(storage.fold_instructions);
            storage.fold_path_weight_mirror =
                upload_cursor_mirror(storage.fold_path_weights);
            storage.fold_device.instructions =
                storage.fold_instruction_mirror.data();
            storage.fold_device.path_weights =
                storage.fold_path_weight_mirror.data();
            plan.fold.device = &storage.fold_device;
        }
        for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
            auto& mirror = storage.prepared_reverse_weight_mirrors[layer];
            mirror = upload_cursor_mirror(storage.prepared_reverse_weights[layer]);
            plan.tables[layer].prepared_reverse_weights =
                mirror.size() == 0 ? nullptr : mirror.data();
        }
    }
}

template <typename Scalar>
std::vector<std::pair<std::string, std::uint64_t>>
mh1_pipeline_forward_allocation_generations(
    const Mh1PipelineWorkspaceT<Scalar>& workspace)
{
    std::vector<std::pair<std::string, std::uint64_t>> result;
    const auto add = [&result](const std::string& name, const auto& buffer) {
        result.emplace_back(name, buffer.allocation_generation());
    };
    auto& payload = *workspace.slot;
    add("node_embeddings", payload.node_embeddings);
    add("node_energies", payload.node_energies);
    add("node_forces", payload.node_forces);
    add("directed_forces", payload.directed_forces);
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const std::string prefix = "l" + std::to_string(layer) + ".";
        auto& state = payload.layers[layer];
        add(prefix + "embeddings", state.embeddings);
        add(prefix + "messages", state.messages);
        add(prefix + "densities", state.densities);
        add(prefix + "node_program", state.node_program);
        add(prefix + "embeddings_adjoint", state.embeddings_adjoint);
        add(prefix + "messages_adjoint", state.messages_adjoint);
        add(prefix + "densities_adjoint", state.densities_adjoint);
        add(prefix + "node_program_adjoint", state.node_program_adjoint);
        auto& scratch = workspace.layer_scratch[layer];
        add(prefix + "up", scratch.up);
        add(prefix + "pre_gate", scratch.pre_gate);
        add(prefix + "interaction_output", scratch.interaction_output);
        add(prefix + "previous_adjoint", scratch.previous_adjoint);
        add(prefix + "message_adjoint", scratch.message_adjoint);
        add(prefix + "up_adjoint", scratch.up_adjoint);
        add(prefix + "density_adjoint", scratch.density_adjoint);
        add(prefix + "gated", scratch.gated);
        add(prefix + "skip_block", scratch.skip_block);
        add(prefix + "contracted", scratch.contracted);
        add(prefix + "pre_gate_row", scratch.pre_gate_row);
        add(prefix + "interaction_row", scratch.interaction_row);
        add(prefix + "pre_gate_adjoint", scratch.pre_gate_adjoint);
        add(prefix + "gated_adjoint", scratch.gated_adjoint);
        add(prefix + "interaction_adjoint", scratch.interaction_adjoint);
        add(prefix + "contracted_adjoint", scratch.contracted_adjoint);
        add(prefix + "up_input_adjoint", scratch.up_input_adjoint);
        add(prefix + "density_path_values", scratch.density_path_values);
        auto& forward = workspace.forward.layers[layer];
        add(prefix + "up_probe", forward.up_probe);
        add(prefix + "linear_parameters", forward.linear_parameters);
    }
    add("forward.attributes", workspace.forward.attributes);
    add("forward.product_elements", workspace.forward.product_elements);
    add("forward.node_species", workspace.forward.node_species);
    add("forward.validation", workspace.forward.validation);
    add("forward.validation_bits", workspace.forward.validation_bits);
    add("reverse.source_adjoint", workspace.reverse.source_adjoint);
    add("reverse.correction", workspace.reverse.correction);
    add("reverse.previous_seed", workspace.reverse.previous_seed);
    add("reverse.stress_tensor", workspace.reverse.stress_tensor);
    add("factored.phi0", workspace.factored_l0.phi0);
    add("factored.dphi0", workspace.factored_l0.dphi0);
    add("factored.node_compact_types",
        workspace.factored_l0.node_compact_types);
    add("factored.neigh_compact_types",
        workspace.factored_l0.neigh_compact_types);
    return result;
}

template <typename Scalar>
Mh1PipelineCursorT<Scalar>::Mh1PipelineCursorT(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1PipelineForwardPlanT<Scalar> plan,
    Mh1PipelineForwardModules modules, const bool stage_timing_enabled)
    : workspace_(workspace)
    , plan_(std::move(plan))
    , modules_(modules)
    , stage_timing_enabled_(stage_timing_enabled)
{
    if (modules_.radial[0] == nullptr || modules_.radial[1] == nullptr
        || modules_.node_program[0] == nullptr
        || modules_.node_program[1] == nullptr || modules_.readout == nullptr)
        throw std::invalid_argument(
            "mh1 forward cursor: every forward stage module must be admitted "
            "before a cursor is constructed");
    if (plan_.tables[0].factored_requested
        && (modules_.radial_reverse == nullptr
            || modules_.node_program_reverse == nullptr))
        throw std::invalid_argument(
            "mh1 forward cursor: the factored route needs the admitted "
            "layer-0 reverse artifact pair");
    admitted_modules_ = modules_;
    report_.stage_timing_enabled = stage_timing_enabled_;
    apply_replacements();
}

template <typename Scalar>
Mh1PipelineCursorT<Scalar>::Mh1PipelineCursorT(
    Mh1PipelineWorkspaceT<Scalar>& workspace, Mh1PipelineReversePlanT<Scalar> plan,
    Mh1PipelineReverseModulesT<Scalar> modules,
    const bool stage_timing_enabled)
    : workspace_(workspace)
    , reverse_plan_(std::move(plan))
    , reverse_modules_(std::move(modules))
    , stage_timing_enabled_(stage_timing_enabled)
    , reverse_configured_(true)
{
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer)
        if (reverse_modules_.radial[layer] == nullptr
            || reverse_modules_.node_program[layer] == nullptr
            || reverse_modules_.message[layer] == nullptr)
            throw std::invalid_argument(
                "mh1 reverse cursor: every reverse stage module must be "
                "admitted before construction");
    if (reverse_modules_.fold == nullptr)
        throw std::invalid_argument(
            "mh1 reverse cursor: the fold module must be admitted");
    checkpoint_ = Checkpoint::forward_complete;
    report_.l0_route = workspace_.factored_l0.forward_route;
    report_.l0_fallback_reason = workspace_.factored_l0.forward_route_reason;
    report_.stage_timing_enabled = stage_timing_enabled_;
    reverse_report_.stage_timing_enabled = stage_timing_enabled_;
    admitted_reverse_modules_ = reverse_modules_;
    apply_replacements();
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::configure_reverse(
    Mh1PipelineReversePlanT<Scalar> plan,
    Mh1PipelineReverseModulesT<Scalar> modules)
{
    if (checkpoint_ != Checkpoint::initial
        && checkpoint_ != Checkpoint::forward_complete)
        throw std::logic_error(
            "mh1 cursor: reverse configuration requires initial, "
            "forward_complete, or reset state");
    if (in_reverse_ && reverse_checkpoint_ != Mh1PipelineReverseCheckpoint::pending)
        throw std::logic_error(
            "mh1 cursor: cannot replace reverse inputs after a reverse step");
    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer)
        if (modules.radial[layer] == nullptr
            || modules.node_program[layer] == nullptr
            || modules.message[layer] == nullptr)
            throw std::invalid_argument(
                "mh1 cursor: every reverse stage module must be admitted");
    if (modules.fold == nullptr)
        throw std::invalid_argument("mh1 cursor: the fold module is not admitted");
    if (plan.storage)
        prepare_mh1_pipeline_reverse_plan(workspace_, plan_, plan);
    reverse_plan_ = std::move(plan);
    reverse_modules_ = std::move(modules);
    admitted_reverse_modules_ = reverse_modules_;
    reverse_configured_ = true;
    reverse_checkpoint_ = Mh1PipelineReverseCheckpoint::pending;
    reverse_report_ = Mh1PipelineReverseReport{};
    reverse_report_.stage_timing_enabled = stage_timing_enabled_;
    failed_ = false;
    failed_checkpoint_.clear();
    apply_replacements();
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::set_retained_product_publisher(
    std::function<void(Mh1PipelineWorkspaceT<Scalar>&)> publisher)
{
    retained_product_publisher_ = std::move(publisher);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::set_product_seed_publisher(
    std::function<void(Mh1PipelineWorkspaceT<Scalar>&, std::size_t)> publisher)
{
    product_seed_publisher_ = std::move(publisher);
}

template <typename Scalar>
bool Mh1PipelineCursorT<Scalar>::finished() const
{
    return in_reverse_
        && reverse_checkpoint_ == Mh1PipelineReverseCheckpoint::finished;
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::apply_replacements()
{
    const auto resolved = [this](const std::size_t index,
        const execution::OperatorModule* admitted)
        -> const execution::OperatorModule* {
        return replaced_[index] ? replacements_[index].get() : admitted;
    };
    if (admitted_modules_.readout != nullptr) {
        modules_.radial[0] =
            resolved(slot_r0_forward, admitted_modules_.radial[0]);
        modules_.radial[1] =
            resolved(slot_r1_forward, admitted_modules_.radial[1]);
        modules_.node_program[0] =
            resolved(slot_h0_forward, admitted_modules_.node_program[0]);
        modules_.node_program[1] =
            resolved(slot_h1_forward, admitted_modules_.node_program[1]);
        modules_.readout = resolved(slot_readout, admitted_modules_.readout);
        modules_.radial_reverse = admitted_modules_.radial_reverse == nullptr
            ? nullptr
            : resolved(slot_r0_reverse, admitted_modules_.radial_reverse);
        modules_.node_program_reverse =
            admitted_modules_.node_program_reverse == nullptr
            ? nullptr
            : resolved(slot_h0_reverse,
                admitted_modules_.node_program_reverse);
        // The forward h1 probe memo keys on this generation; only an
        // `h1_forward` replacement changes it. The baseline stays 0.
        modules_.h1_artifact_generation = artifact_generation_[slot_h1_forward];
    }
    if (reverse_configured_) {
        reverse_modules_.radial[0] =
            resolved(slot_r0_reverse, admitted_reverse_modules_.radial[0]);
        reverse_modules_.radial[1] =
            resolved(slot_r1_reverse, admitted_reverse_modules_.radial[1]);
        reverse_modules_.node_program[0] =
            resolved(slot_h0_reverse, admitted_reverse_modules_.node_program[0]);
        reverse_modules_.node_program[1] =
            resolved(slot_h1_reverse, admitted_reverse_modules_.node_program[1]);
        reverse_modules_.message[0] =
            resolved(slot_m0_reverse, admitted_reverse_modules_.message[0]);
        reverse_modules_.message[1] =
            resolved(slot_m1_reverse, admitted_reverse_modules_.message[1]);
        // `h1_reverse` serves both the reverse h launch and `fold`; both
        // aliases address the same committed module.
        reverse_modules_.fold =
            resolved(slot_h1_reverse, admitted_reverse_modules_.fold);
        // Reverse memos key on the serving artifact generation. The admitted
        // baseline comes from the configured module set; a swap offsets it so
        // a warm validation/proof is never reused for a different artifact.
        reverse_modules_.h_artifact_generation[0] =
            admitted_reverse_modules_.h_artifact_generation[0]
            + artifact_generation_[slot_h0_reverse];
        reverse_modules_.h_artifact_generation[1] =
            admitted_reverse_modules_.h_artifact_generation[1]
            + artifact_generation_[slot_h1_reverse];
        reverse_modules_.message_artifact_generation[0] =
            admitted_reverse_modules_.message_artifact_generation[0]
            + artifact_generation_[slot_m0_reverse];
        reverse_modules_.message_artifact_generation[1] =
            admitted_reverse_modules_.message_artifact_generation[1]
            + artifact_generation_[slot_m1_reverse];
    }
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::mark_consumed(
    const std::string_view transition)
{
    const std::string name(transition);
    if (std::find(consumed_transitions_.begin(), consumed_transitions_.end(),
            name) == consumed_transitions_.end())
        consumed_transitions_.push_back(name);
}

template <typename Scalar>
const execution::OperatorModule*
Mh1PipelineCursorT<Scalar>::current_artifact_module(
    const std::size_t slot_index) const
{
    const auto& slots = mh1_pipeline_artifact_stages();
    if (slot_index >= slots.size())
        return nullptr;
    const auto& slot = *slots[slot_index];
    if (!slot.reverse) {
        switch (slot.kind) {
        case Mh1StageKind::radial:
            return modules_.radial[slot.layer];
        case Mh1StageKind::node_program:
            return modules_.node_program[slot.layer];
        case Mh1StageKind::readout:
            return modules_.readout;
        default:
            return nullptr;
        }
    }
    if (!reverse_configured_)
        return nullptr;
    switch (slot.kind) {
    case Mh1StageKind::radial:
        return reverse_modules_.radial[slot.layer];
    case Mh1StageKind::node_program:
        return reverse_modules_.node_program[slot.layer];
    case Mh1StageKind::message:
        return reverse_modules_.message[slot.layer];
    default:
        return nullptr;
    }
}

template <typename Scalar>
std::vector<std::string> Mh1PipelineCursorT<Scalar>::artifact_coverage(
    const std::string& stage) const
{
    return mh1_artifact_coverage(stage);
}

template <typename Scalar>
std::vector<std::string> Mh1PipelineCursorT<Scalar>::consumed_transitions(
    const std::string& stage) const
{
    const auto& coverage = mh1_artifact_coverage(stage);
    if (finished())
        return coverage;
    std::vector<std::string> consumed;
    for (const auto& transition : coverage)
        if (std::find(consumed_transitions_.begin(),
                consumed_transitions_.end(), transition)
            != consumed_transitions_.end())
            consumed.push_back(transition);
    return consumed;
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::record_launch(
    const std::size_t slot_index, const execution::OperatorModule& module)
{
    launched_module_paths_[slot_index] = module.path();
}

template <typename Scalar>
std::string Mh1PipelineCursorT<Scalar>::launched_module_path(
    const std::string& stage) const
{
    return launched_module_paths_[mh1_artifact_slot(stage)];
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::record_preflight(
    const std::size_t slot_index, const execution::OperatorModule& module)
{
    preflight_module_paths_[slot_index] = module.path();
}

template <typename Scalar>
std::string Mh1PipelineCursorT<Scalar>::preflight_module_path(
    const std::string& stage) const
{
    return preflight_module_paths_[mh1_artifact_slot(stage)];
}

template <typename Scalar>
std::uint64_t Mh1PipelineCursorT<Scalar>::artifact_generation(
    const std::string& stage) const
{
    return artifact_generation_[mh1_artifact_slot(stage)];
}

template <typename Scalar>
std::uint64_t Mh1PipelineCursorT<Scalar>::swap_stage(
    const Mh1PipelineStageSwapRequest& request)
{
    const auto& slots = mh1_pipeline_artifact_stages();
    const std::size_t index = mh1_artifact_slot(request.stage);
    const auto& slot = *slots[index];
    if (!slot.reverse && admitted_modules_.readout == nullptr)
        throw std::logic_error("MH1 cursor has no forward module set; forward "
            "artifact swaps require a forward cursor");
    if (request.stage_code
        != static_cast<std::int32_t>(mh1_stage_slot_code(slot)))
        throw std::invalid_argument("MH1 stage '" + request.stage
            + "' candidate stage code " + std::to_string(request.stage_code)
            + " does not match sequence v3's "
            + std::to_string(mh1_stage_slot_code(slot)) + ".");
    const auto consumed = consumed_transitions(request.stage);
    if (!consumed.empty()) {
        std::string served;
        for (std::size_t position = 0; position < consumed.size(); ++position) {
            if (position != 0)
                served += ", ";
            served += "'" + consumed[position] + "'";
        }
        throw std::logic_error("artifact '" + request.stage
            + "' already served transition(s) " + served
            + " in this evaluation; call reset() before selecting another "
              "candidate");
    }
    if (request.path.empty() || request.artifact_id.empty()
        || request.stage_fingerprint.size() != 64
        || request.cache_key.size() != 64
        || request.artifact_sha256.size() != 64 || request.target.empty()
        || request.variant.empty() || request.topology.empty())
        throw std::invalid_argument(
            "MH1 stage swap request identity is invalid.");
    if (request.artifact_id != request.stage + ":" + request.variant)
        throw std::invalid_argument(
            "MH1 stage swap request artifact id does not match its stage and "
            "variant.");
    const std::string runtime_target = build_backend_name();
    if (request.target != runtime_target)
        throw std::invalid_argument("MH1 stage '" + request.stage
            + "' target: '" + request.target + "' != '" + runtime_target
            + "'.");
    symmetrix::execution::OperatorModuleExpectation expectation;
    expectation.kind = SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1;
    expectation.artifact_id = request.artifact_id;
    expectation.structure_fingerprint = request.stage_fingerprint;
    expectation.target = request.target;
    expectation.scalar_kind = std::is_same_v<Scalar, float>
        ? SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT32_V1
        : SYMMETRIX_JIT_OPERATOR_SCALAR_FLOAT64_V1;
    expectation.scalar_size = static_cast<std::uint32_t>(sizeof(Scalar));
    expectation.max_threads_per_block = 1024;
    expectation.stage = request.stage;
    // Named local: the expectation holds string_views that must outlive it.
    const std::string entry_point =
        request.stage == "r0_forward" || request.stage == "h0_forward"
            || request.stage == "r0_reverse" || request.stage == "h0_reverse"
        ? "symmetrix_mh1_" + request.stage + "_unfactored"
        : "symmetrix_mh1_" + request.stage;
    expectation.expected_entry_point = entry_point;
    expectation.cache_key = request.cache_key;
    expectation.cubin_sha256 = request.artifact_sha256;
    expectation.expected_topology = request.topology;
    expectation.stage_index = static_cast<std::int32_t>(index);
    expectation.stage_code = request.stage_code;
    expectation.sequence_version = symmetrix::mh1_pipeline::
        mh1_pipeline_sequence_version;
    expectation.source_free = request.source_free;
    // Load into a temporary: any artifact identity, topology, cache, or
    // dlopen failure throws before this cursor is touched.
    auto candidate = std::make_unique<execution::OperatorModule>(
        execution::OperatorModule::load(request.path, expectation));
    const auto* existing = current_artifact_module(index);
    if (existing != nullptr) {
        const bool route_changed =
            candidate->kind() != existing->kind()
            || candidate->mh1_stage_descriptor()
                != existing->mh1_stage_descriptor()
            || candidate->mh1_factored_entry_ready()
                != existing->mh1_factored_entry_ready()
            || candidate->mh1_radial_threads()
                != existing->mh1_radial_threads()
            || candidate->mh1_reverse_panel_count()
                != existing->mh1_reverse_panel_count()
            || candidate->mh1_fold_phase_count()
                != existing->mh1_fold_phase_count();
        if (route_changed)
            throw std::runtime_error("MH1 stage '" + request.stage
                + "' rejects a route/capability change; swap_stage preserves "
                  "the artifact's topology, access, and launch contract (create "
                  "a new session for a route change)");
    }
    // Commit: pointer move, generation bump, and the serving memo keys only.
    // The workspace, plan, packet packs, bundle generation, and every other
    // artifact are untouched.
    replacements_[index] = std::move(candidate);
    replaced_[index] = true;
    ++artifact_generation_[index];
    apply_replacements();
    return artifact_generation_[index];
}

template <typename Scalar>
Mh1PipelineCursorT<Scalar>::~Mh1PipelineCursorT() = default;

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::advance(
    const Mh1PipelineForwardCheckpoint checkpoint)
{
    // The first transition out of `initial` (including after reset()) rebuilds
    // the compact stream from the geometry the plan currently holds. A plan
    // without the retained candidate topology is the explicit-geometry
    // qualification harness: its composition owns the producer.
    if (checkpoint_ == Checkpoint::initial && has_candidate_topology())
        compact_current_geometry();
    switch (checkpoint) {
    case Checkpoint::begin:
        execute_begin();
        break;
    case Checkpoint::embedding:
        execute_embedding();
        break;
    case Checkpoint::h0_up:
        execute_layer_pack(0);
        execute_layer_up(0);
        break;
    case Checkpoint::h0_route:
        execute_h0_route();
        break;
    case Checkpoint::r0_forward:
        execute_layer_radial(0);
        break;
    case Checkpoint::h0_forward:
        execute_layer_h(0);
        break;
    case Checkpoint::h1_up:
        execute_layer_pack(1);
        execute_layer_up(1);
        break;
    case Checkpoint::h1_probe:
        execute_h1_probe();
        break;
    case Checkpoint::r1_forward:
        execute_layer_radial(1);
        break;
    case Checkpoint::h1_forward:
        execute_layer_h(1);
        break;
    case Checkpoint::retained_product:
        execute_retained_product();
        break;
    case Checkpoint::readout:
        execute_readout();
        break;
    case Checkpoint::energy_tail:
        execute_energy_tail();
        break;
    case Checkpoint::forward_complete:
        execute_forward_complete();
        break;
    case Checkpoint::initial:
        throw std::logic_error(
            "mh1 forward cursor: 'initial' is not a transition");
    }
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_begin()
{
    report_ = begin_mh1_pipeline_forward(workspace_, plan_.graph,
        plan_.embedding, plan_.tables.data(), stage_timing_enabled_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_embedding()
{
    execute_mh1_pipeline_embedding(
        workspace_, plan_.graph, plan_.embedding, report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_layer_pack(const std::size_t layer)
{
    execute_mh1_pipeline_forward_layer_pack(
        workspace_, layer, modules_.bundle_generation, report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_layer_up(const std::size_t layer)
{
    // Layer 0's up is the reduced table gather; only layer 1's interlude is a
    // launch of the `h1_forward` artifact.
    if (layer == 1)
        mark_consumed("h1_up");
    execute_mh1_pipeline_forward_layer_up(workspace_, plan_.graph, layer,
        plan_.tables[layer], node_program_module(layer), report_);
    if (hidden_exchange_)
        hidden_exchange_(layer);
    // Identity is evidence of a completed launch, never of an attempt.
    if (layer == 1)
        record_launch(slot_h1_forward, node_program_module(1));
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_h0_route()
{
    execute_mh1_pipeline_forward_layer_route(workspace_, plan_.graph,
        plan_.tables[0], radial_module(0), node_program_module(0),
        modules_.radial_reverse, modules_.node_program_reverse, report_);
    // The preflight is a capability consultation, not a launch: only a
    // genuinely requested factored route consults the reverse alias pair, and
    // the record is kept in its own namespace after the consultation returns.
    if (!plan_.tables[0].factored_requested)
        return;
    record_preflight(slot_r0_forward, radial_module(0));
    record_preflight(slot_h0_forward, node_program_module(0));
    if (modules_.radial_reverse != nullptr)
        record_preflight(slot_r0_reverse, *modules_.radial_reverse);
    if (modules_.node_program_reverse != nullptr)
        record_preflight(slot_h0_reverse, *modules_.node_program_reverse);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_layer_radial(
    const std::size_t layer)
{
    mark_consumed(layer == 0 ? "r0_forward" : "r1_forward");
    execute_mh1_pipeline_forward_layer_radial(workspace_, plan_.graph, layer,
        plan_.tables[layer], radial_module(layer), report_);
    record_launch(layer == 0 ? slot_r0_forward : slot_r1_forward,
        radial_module(layer));
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_layer_h(const std::size_t layer)
{
    mark_consumed(layer == 0 ? "h0_forward" : "h1_forward");
    execute_mh1_pipeline_forward_layer_h(
        workspace_, plan_.graph, layer, node_program_module(layer), report_);
    record_launch(layer == 0 ? slot_h0_forward : slot_h1_forward,
        node_program_module(layer));
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_h1_probe()
{
    mark_consumed("h1_probe");
    execute_mh1_pipeline_forward_layer_probe(workspace_, plan_.graph, 1,
        modules_.bundle_generation, modules_.h1_artifact_generation,
        node_program_module(1), report_);
    record_launch(slot_h1_forward, node_program_module(1));
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_readout()
{
    mark_consumed("readout");
    execute_mh1_pipeline_readout(
        workspace_, plan_.graph, *modules_.readout, report_);
    record_launch(slot_readout, *modules_.readout);
}

// The retained-basis composition. Its order (both layers' h outputs exist, and
// layer l+1 reads layer l's product) and its guard (a consumer asked for the
// features) are the evaluator's; the cursor owns only that it runs here, once,
// between `h1_forward` and `readout`.
template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_retained_product()
{
    if (!retained_product_publisher_)
        return;
    retained_product_publisher_(workspace_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_energy_tail()
{
    execute_mh1_pipeline_energy_tail(workspace_, plan_.graph, report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_forward_complete()
{
    require_mh1_pipeline_forward_accounting(report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_reverse_layer(
    const std::size_t layer, const Mh1PipelineReverseCheckpoint checkpoint)
{
    const bool h_reverse =
        checkpoint == Mh1PipelineReverseCheckpoint::h0_reverse
        || checkpoint == Mh1PipelineReverseCheckpoint::h1_reverse;
    // `m0_reverse`/`m1_reverse` are superseded slots: their checkpoint is
    // consumed and reported but launches nothing. The zero-adjoint proof of
    // their artifact is CI-only (`prove_message_zero_adjoint`).
    if (!h_reverse
        && (checkpoint == Mh1PipelineReverseCheckpoint::m0_reverse
            || checkpoint == Mh1PipelineReverseCheckpoint::m1_reverse))
        return;
    const std::size_t slot_index = h_reverse
        ? (layer == 0 ? slot_h0_reverse : slot_h1_reverse)
        : (layer == 0 ? slot_r0_reverse : slot_r1_reverse);
    const execution::OperatorModule* launched_module = h_reverse
        ? reverse_modules_.node_program[layer]
        : reverse_modules_.radial[layer];
    mark_consumed(mh1_pipeline_reverse_checkpoint_name(checkpoint));
    const auto& radial = *reverse_modules_.radial[layer];
    const auto& node_program = *reverse_modules_.node_program[layer];
    const auto artifact = h_reverse
        ? reverse_modules_.h_artifact_generation[layer]
        : reverse_modules_.message_artifact_generation[layer];
    if (h_reverse)
        execute_mh1_pipeline_reverse_h(workspace_, reverse_plan_.graph, layer,
            reverse_modules_.bundle_generation, artifact,
            reverse_plan_.tables[layer], radial, node_program,
            reverse_report_);
    else
        execute_mh1_pipeline_reverse_radial(workspace_, reverse_plan_.graph,
            layer, reverse_modules_.bundle_generation, artifact,
            reverse_plan_.tables[layer], radial, node_program,
            reverse_report_);
    if (!h_reverse && hidden_exchange_)
        hidden_exchange_(layer);
    record_launch(slot_index, *launched_module);
}

template <typename Scalar>
Mh1PipelineMessageZeroAdjointProof
Mh1PipelineCursorT<Scalar>::prove_message_zero_adjoint(const std::size_t layer)
{
    const std::string name = "m" + std::to_string(layer) + "_reverse";
    if (layer >= mh1_pipeline_layer_count)
        throw std::invalid_argument(
            "unknown MH1 reverse checkpoint '" + name + "'");
    if (position() != name)
        throw std::invalid_argument("the CI-only message zero-adjoint proof "
            "runs at checkpoint '" + name + "'; the cursor is at '"
            + position() + "'");
    return prove_mh1_pipeline_message_zero_adjoint(workspace_,
        reverse_plan_.graph, layer, reverse_plan_.tables[layer],
        *reverse_modules_.message[layer]);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_reverse_fold()
{
    mark_consumed("fold");
    execute_mh1_pipeline_reverse_fold(workspace_, reverse_plan_.fold,
        reverse_plan_.tables[1].prepared_reverse_weights,
        *reverse_modules_.fold, reverse_report_);
    record_launch(slot_h1_reverse, *reverse_modules_.fold);
}

// One layer's consumer-seed merge: the seed folds through the layer's product
// linear into the carrier the following reverse reads. The step runs after
// whatever rewrites that carrier in this evaluation -- `readout` for the top
// layer, `fold` for a descending one -- so it never inherits a poisoned or a
// previously accumulated baseline.
template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_product_seed(const std::size_t layer)
{
    if (!product_seed_publisher_)
        return;
    product_seed_publisher_(workspace_, layer);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_reverse_zbl()
{
    if (reverse_modules_.zbl)
        reverse_modules_.zbl(workspace_, reverse_plan_.graph, reverse_report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::execute_reverse_end(
    const Mh1PipelineReverseCheckpoint checkpoint)
{
    if (checkpoint == Mh1PipelineReverseCheckpoint::node_forces)
        end_mh1_pipeline_reverse_node_forces(workspace_, reverse_plan_.graph,
            reverse_plan_.volume, reverse_report_);
    else if (checkpoint == Mh1PipelineReverseCheckpoint::stress)
        end_mh1_pipeline_reverse_stress(workspace_, reverse_plan_.graph,
            reverse_plan_.volume, reverse_report_);
    else
        end_mh1_pipeline_reverse_directed_forces(workspace_, reverse_plan_.graph,
            reverse_plan_.volume, reverse_report_);
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::advance_reverse(
    const Mh1PipelineReverseCheckpoint checkpoint)
{
    using ReverseCheckpoint = Mh1PipelineReverseCheckpoint;
    switch (checkpoint) {
    case ReverseCheckpoint::reverse_begin:
        reverse_report_ = begin_mh1_pipeline_reverse(workspace_,
            reverse_plan_.graph, reverse_plan_.tables.data(), reverse_plan_.fold,
            reverse_plan_.volume, stage_timing_enabled_);
        reverse_report_.l0_route = report_.l0_route;
        reverse_report_.l0_fallback_reason = report_.l0_fallback_reason;
        break;
    case ReverseCheckpoint::h1_product_seed:
        execute_product_seed(1);
        break;
    case ReverseCheckpoint::h1_reverse:
    case ReverseCheckpoint::m1_reverse:
    case ReverseCheckpoint::r1_reverse:
        execute_reverse_layer(1, checkpoint);
        break;
    case ReverseCheckpoint::fold:
        execute_reverse_fold();
        break;
    case ReverseCheckpoint::h0_product_seed:
        execute_product_seed(0);
        break;
    case ReverseCheckpoint::h0_reverse:
    case ReverseCheckpoint::m0_reverse:
    case ReverseCheckpoint::r0_reverse:
        execute_reverse_layer(0, checkpoint);
        break;
    case ReverseCheckpoint::zbl:
        execute_reverse_zbl();
        break;
    case ReverseCheckpoint::node_forces:
    case ReverseCheckpoint::stress:
    case ReverseCheckpoint::directed_forces:
        execute_reverse_end(checkpoint);
        break;
    case ReverseCheckpoint::finished:
        break;
    case ReverseCheckpoint::pending:
        throw std::logic_error("mh1 reverse cursor: pending is not a transition");
    }
}

template <typename Scalar>
Mh1PipelineForwardStep Mh1PipelineCursorT<Scalar>::step()
{
    using ReverseCheckpoint = Mh1PipelineReverseCheckpoint;
    if (failed_)
        throw std::logic_error("mh1 cursor: session failed at '"
            + failed_checkpoint_ + "'; reset before another transition");
    if (finished())
        throw std::logic_error("mh1 cursor: the session is finished");
    if (checkpoint_ == Checkpoint::forward_complete && !reverse_configured_)
        throw std::invalid_argument(
            "mh1 forward cursor: the cursor has already completed its "
            "transitions");

    const bool start_reverse = checkpoint_ == Checkpoint::forward_complete
        && reverse_configured_ && !in_reverse_;
    auto next_reverse = start_reverse
        ? ReverseCheckpoint::reverse_begin
        : static_cast<ReverseCheckpoint>(
            static_cast<int>(reverse_checkpoint_) + 1);
    if ((start_reverse || in_reverse_)
        && next_reverse == ReverseCheckpoint::zbl && !reverse_modules_.zbl)
        next_reverse = ReverseCheckpoint::node_forces;
    const auto next_forward = static_cast<Checkpoint>(
        static_cast<int>(checkpoint_) + 1);
    Mh1PipelineForwardStep info;
    info.checkpoint = start_reverse || in_reverse_
        ? mh1_pipeline_reverse_checkpoint_name(next_reverse)
        : mh1_pipeline_forward_checkpoint_name(next_forward);
    if ((start_reverse || in_reverse_)
        && (next_reverse == ReverseCheckpoint::m0_reverse
            || next_reverse == ReverseCheckpoint::m1_reverse)) {
        // A superseded slot's checkpoint: consumed and reported, launches
        // nothing. Its zero-adjoint proof is CI-only.
        info.executed = false;
        info.memoized = false;
    } else if (!start_reverse && !in_reverse_
        && next_forward == Checkpoint::h1_probe) {
        const auto& scratch = workspace_.forward.layers[1];
        const bool warm =
            scratch.up_validated_generation == modules_.bundle_generation
            && scratch.up_validated_artifact_generation
                == modules_.h1_artifact_generation;
        info.executed = !warm;
        info.memoized = warm;
    }
    // A retained-basis step with no publisher publishes nothing; it is not a
    // memoized launch, so `executed` alone carries the distinction.
    if (start_reverse || in_reverse_) {
        if ((next_reverse == ReverseCheckpoint::h1_product_seed
                || next_reverse == ReverseCheckpoint::h0_product_seed)
            && !product_seed_publisher_) {
            info.executed = false;
            info.memoized = false;
        }
    } else if (next_forward == Checkpoint::retained_product
        && !retained_product_publisher_) {
        info.executed = false;
        info.memoized = false;
    }
    try {
        if (start_reverse || in_reverse_) {
            in_reverse_ = true;
            advance_reverse(next_reverse);
            reverse_checkpoint_ = next_reverse;
        } else {
            advance(next_forward);
            checkpoint_ = next_forward;
        }
    } catch (const std::invalid_argument& error) {
        failed_ = true;
        failed_checkpoint_ = info.checkpoint;
        throw std::invalid_argument("mh1 cursor checkpoint '" + info.checkpoint
            + "': " + error.what());
    } catch (const std::exception& error) {
        failed_ = true;
        failed_checkpoint_ = info.checkpoint;
        throw std::runtime_error("mh1 cursor checkpoint '" + info.checkpoint
            + "': " + error.what());
    }
    return info;
}

template <typename Scalar>
Mh1PipelineForwardReport Mh1PipelineCursorT<Scalar>::run_all()
{
    while (!finished()
        && (checkpoint_ != Checkpoint::forward_complete || reverse_configured_))
        step();
    return report_;
}

template <typename Scalar>
Mh1PipelineForwardReport Mh1PipelineCursorT<Scalar>::run_until(
    const std::string& checkpoint)
{
    const int forward_target = mh1_pipeline_forward_checkpoint_index(checkpoint);
    if (forward_target >= 0) {
        if (forward_target == 0)
            throw std::invalid_argument(
                "mh1 forward cursor: 'initial' does not name a runnable forward "
                "checkpoint");
        if (in_reverse_ || forward_target <= static_cast<int>(checkpoint_))
            throw std::invalid_argument("mh1 cursor: cannot run until '"
                + checkpoint + "' from position '" + position()
                + "'; checkpoints advance only");
        while (static_cast<int>(checkpoint_) < forward_target)
            step();
        return report_;
    }
    const int reverse_target = mh1_pipeline_reverse_checkpoint_index(checkpoint);
    if (reverse_target < 0)
        throw std::invalid_argument(
            "mh1 cursor: unknown checkpoint '" + checkpoint + "'");
    if (!reverse_configured_)
        throw std::invalid_argument(
            "mh1 cursor: reverse inputs are not configured");
    if (reverse_target == static_cast<int>(Mh1PipelineReverseCheckpoint::zbl)
        && !reverse_modules_.zbl)
        throw std::invalid_argument(
            "mh1 cursor: checkpoint 'zbl' is not configured for this model");
    if (in_reverse_
        && reverse_target <= static_cast<int>(reverse_checkpoint_))
        throw std::invalid_argument("mh1 cursor: cannot run until '" + checkpoint
            + "' from position '" + position() + "'; checkpoints advance only");
    while (!in_reverse_
        || static_cast<int>(reverse_checkpoint_) < reverse_target)
        step();
    return report_;
}

template <typename Scalar>
std::string Mh1PipelineCursorT<Scalar>::position() const
{
    if (in_reverse_
        && reverse_checkpoint_ != Mh1PipelineReverseCheckpoint::pending)
        return mh1_pipeline_reverse_checkpoint_name(reverse_checkpoint_);
    return mh1_pipeline_forward_checkpoint_name(checkpoint_);
}

template <typename Scalar>
std::vector<std::string> Mh1PipelineCursorT<Scalar>::checkpoints() const
{
    std::vector<std::string> names;
    if (modules_.readout != nullptr)
        names = mh1_pipeline_forward_checkpoints();
    if (reverse_configured_) {
        for (std::size_t index = 1; index < std::size(reverse_checkpoint_names);
            ++index) {
            if (index == static_cast<std::size_t>(
                    Mh1PipelineReverseCheckpoint::zbl)
                && !reverse_modules_.zbl)
                continue;
            names.emplace_back(reverse_checkpoint_names[index]);
        }
    }
    return names;
}

template <typename Scalar>
std::vector<std::string> Mh1PipelineCursorT<Scalar>::coverage() const
{
    return mh1_pipeline_forward_superseded_slots();
}

template <typename Scalar>
Mh1PipelineForwardStateMetadata
Mh1PipelineCursorT<Scalar>::state_metadata() const
{
    Mh1PipelineForwardStateMetadata metadata;
    metadata.bundle_generation = modules_.bundle_generation;
    metadata.l0_pack_generation =
        workspace_.forward.layers[0].linear_parameters_generation;
    metadata.l1_pack_generation =
        workspace_.forward.layers[1].linear_parameters_generation;
    metadata.h1_probe_generation =
        workspace_.forward.layers[1].up_validated_generation;
    metadata.h1_artifact_generation = modules_.h1_artifact_generation;
    metadata.h1_probe_artifact_generation =
        workspace_.forward.layers[1].up_validated_artifact_generation;
    const auto& record = workspace_.factored_l0;
    metadata.l0_route = record.forward_route;
    metadata.l0_route_reason = record.forward_route_reason;
    metadata.l0_projection_backend = report_.l0_projection_backend;
    metadata.l0_route_requested = record.forward_route_requested;
    metadata.l0_route_evaluated = record.forward_route_evaluated;
    metadata.projection_gemms = report_.projection_gemms;
    metadata.num_nodes = reverse_configured_
        ? reverse_plan_.graph.num_nodes : plan_.graph.num_nodes;
    metadata.num_edges = reverse_configured_
        ? reverse_plan_.graph.num_edges : plan_.graph.num_edges;
    return metadata;
}

// The forward state projection, shared by the cursor's `state_view()` and the
// full-forward control (which captures the same rows from the report the
// production entry returned). The body is written against the cursor's member
// names, so the cursor-free entry aliases its parameters to those names.
// `include_generation_metadata` adds raw process-local resource identities to
// the field descriptors; only `field_signatures()` asks for them, since they
// are same-session transition-integrity inputs, never compared logical fields.
namespace {

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_forward_state_view_impl(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes,
    const Mh1PipelineForwardReport& report,
    const Mh1PipelineForwardCheckpoint checkpoint,
    const bool include_generation_metadata)
{
    auto& workspace_ = workspace;
    const auto& report_ = report;
    const auto checkpoint_ = checkpoint;
    Mh1PipelineCursorStateT<Scalar> state;
    state.scalars =
        std::make_shared<std::array<std::int32_t, scalar_count>>();
    auto& scalars = *state.scalars;
    auto& view = state.view;
    view.backend = build_backend_name();
    view.checkpoint = mh1_pipeline_forward_checkpoint_name(checkpoint);

    const auto& record = workspace_.factored_l0;
    const bool factored = record.forward_route_evaluated
        && record.forward_route == "factored";
    scalars[scalar_route_factored] = factored ? 1 : 0;
    scalars[scalar_route_evaluated] = record.forward_route_evaluated ? 1 : 0;
    scalars[scalar_route_requested] = record.forward_route_requested ? 1 : 0;
    scalars[scalar_projection_gemms] =
        scalar_generation(report_.projection_gemms);
    scalars[scalar_projection_backend] =
        projection_backend_code(report_.l0_projection_backend);
    scalars[scalar_l0_pack_generation] = scalar_generation(
        workspace_.forward.layers[0].linear_parameters_generation);
    scalars[scalar_l1_pack_generation] = scalar_generation(
        workspace_.forward.layers[1].linear_parameters_generation);
    scalars[scalar_h1_probe_generation] = scalar_generation(
        workspace_.forward.layers[1].up_validated_generation);
    scalars[scalar_h1_artifact_generation] = scalar_generation(
        workspace_.forward.layers[1].up_validated_artifact_generation);

    auto& payload = *workspace_.slot;
    const auto& widths = workspace_.widths.layers;
    const auto nodes = static_cast<std::int64_t>(num_nodes);
    const auto at = [checkpoint](const Checkpoint target) {
        return static_cast<int>(checkpoint) >= static_cast<int>(target);
    };

    // Task 7: the untiled h-stage group (`up`, `pre_gate`,
    // `interaction_output`) addresses `layer_scratch`, which is sized only for
    // the untiled route. In tiled mode the h stage writes per-tile scratch (or
    // a policy-retained full-N seam), so the untiled registration would name a
    // buffer this walk does not own. The untiled branches below are unchanged;
    // the mode gate merely omits the group when tiled.
    const bool tiled = workspace_.tile_mode == Mh1PipelineTileMode::tiled;

    // The `e` interlude's output is layer 0's node-program input.
    add_forward_buffer_field<Scalar>(view, "node_embeddings",
        payload.node_embeddings,
        {nodes, static_cast<std::int64_t>(widths[0].layer_input)},
        nodes * static_cast<std::int64_t>(widths[0].layer_input),
        at(Checkpoint::embedding));

    for (std::size_t layer = 0; layer < mh1_pipeline_layer_count; ++layer) {
        const std::string prefix = "l" + std::to_string(layer) + ".";
        const auto& width = widths[layer];
        auto& scratch = workspace_.layer_scratch[layer];
        auto& layer_state = payload.layers[layer];
        const auto layer_up = layer == 0 ? Checkpoint::h0_up
                                         : Checkpoint::h1_up;
        const auto layer_radial = layer == 0 ? Checkpoint::r0_forward
                                             : Checkpoint::r1_forward;
        const auto layer_h = layer == 0 ? Checkpoint::h0_forward
                                        : Checkpoint::h1_forward;
        if (!tiled)
            add_forward_buffer_field<Scalar>(view, prefix + "up", scratch.up,
                {nodes, static_cast<std::int64_t>(width.up)},
                nodes * static_cast<std::int64_t>(width.up), at(layer_up));
        // Layer 0's messages are never written under the factored route (the
        // factored r0 writes Phi0 instead), so they are invalid there, never a
        // stale zero.
        const bool messages_valid =
            at(layer_radial) && !(layer == 0 && factored);
        add_forward_buffer_field<Scalar>(view, prefix + "messages",
            layer_state.messages,
            {nodes, static_cast<std::int64_t>(width.messages)},
            nodes * static_cast<std::int64_t>(width.messages),
            messages_valid);
        add_forward_buffer_field<Scalar>(view, prefix + "densities",
            layer_state.densities, {nodes}, nodes, at(layer_radial));
        add_forward_buffer_field<Scalar>(view, prefix + "node_program",
            layer_state.node_program,
            {nodes, static_cast<std::int64_t>(width.layer_output)},
            nodes * static_cast<std::int64_t>(width.layer_output),
            at(layer_h));
        // The pre-gate slab's validity boundary differs by route: the factored
        // projection writes it at r0, the legacy h stage writes it at h.
        const bool pre_gate_valid = layer == 0 && factored
            ? at(Checkpoint::r0_forward) : at(layer_h);
        if (!tiled) {
            add_forward_buffer_field<Scalar>(view, prefix + "pre_gate",
                scratch.pre_gate,
                {nodes, static_cast<std::int64_t>(width.pre_gate)},
                nodes * static_cast<std::int64_t>(width.pre_gate),
                pre_gate_valid);
            add_forward_buffer_field<Scalar>(view, prefix + "interaction_output",
                scratch.interaction_output,
                {nodes, static_cast<std::int64_t>(width.interaction_output)},
                nodes * static_cast<std::int64_t>(width.interaction_output),
                at(layer_h));
        }
        add_forward_buffer_field<Scalar>(view, prefix + "node_program_adjoint",
            layer_state.node_program_adjoint,
            {nodes, static_cast<std::int64_t>(width.layer_output)},
            nodes * static_cast<std::int64_t>(width.layer_output),
            at(Checkpoint::readout));
    }

    // The readout seeds partial energies; the tail completes them. Before the
    // readout the accumulator is stale read-modify-write state, so it is
    // invalid rather than a comparable zero.
    const bool energies_seeded = at(Checkpoint::readout);
    const bool energies_final = at(Checkpoint::energy_tail);
    add_forward_buffer_field<double>(view, "node_energies",
        payload.node_energies, {nodes}, nodes, energies_seeded,
        energies_seeded && !energies_final
            ? std::string("readout_seed") : std::string());

    // Exact generation and route metadata. The pointers address the shared
    // scalar block above, which the returned state keeps alive.
    const bool route_valid = at(Checkpoint::h0_route);
    add_exact_scalar_field(view, "l0.route_factored",
        &scalars[scalar_route_factored], route_valid);
    add_exact_scalar_field(view, "l0.route_evaluated",
        &scalars[scalar_route_evaluated], route_valid);
    add_exact_scalar_field(view, "l0.route_requested",
        &scalars[scalar_route_requested], route_valid);
    add_exact_scalar_field(view, "l0.projection_gemms",
        &scalars[scalar_projection_gemms], route_valid);
    add_exact_scalar_field(view, "l0.projection_backend",
        &scalars[scalar_projection_backend], route_valid);
    if (include_generation_metadata) {
        add_exact_scalar_field(view, "l0.pack_generation",
            &scalars[scalar_l0_pack_generation], at(Checkpoint::h0_up));
        add_exact_scalar_field(view, "l1.pack_generation",
            &scalars[scalar_l1_pack_generation], at(Checkpoint::h1_up));
        add_exact_scalar_field(view, "l1.probe_generation",
            &scalars[scalar_h1_probe_generation], at(Checkpoint::h1_probe));
        add_exact_scalar_field(view, "l1.probe_artifact_generation",
            &scalars[scalar_h1_artifact_generation], at(Checkpoint::h1_probe));
    }
    return state;
}

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_reverse_state_view_impl(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes,
    const Mh1PipelineForwardReport& forward_report,
    const Mh1PipelineReverseCheckpoint checkpoint,
    const bool include_generation_metadata)
{
    auto state = mh1_pipeline_forward_state_view_impl<Scalar>(workspace,
        num_nodes, forward_report,
        Mh1PipelineForwardCheckpoint::forward_complete,
        include_generation_metadata);
    add_reverse_state_fields(state.view, workspace, checkpoint, *state.scalars,
        include_generation_metadata);
    return state;
}

} // namespace

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_forward_state_view(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes,
    const Mh1PipelineForwardReport& report,
    const Mh1PipelineForwardCheckpoint checkpoint)
{
    return mh1_pipeline_forward_state_view_impl<Scalar>(
        workspace, num_nodes, report, checkpoint, false);
}

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> mh1_pipeline_reverse_state_view(
    Mh1PipelineWorkspaceT<Scalar>& workspace, const std::size_t num_nodes,
    const Mh1PipelineForwardReport& forward_report,
    const Mh1PipelineReverseCheckpoint checkpoint)
{
    return mh1_pipeline_reverse_state_view_impl<Scalar>(
        workspace, num_nodes, forward_report, checkpoint, false);
}

template <typename Scalar>
Mh1PipelineCursorStateT<Scalar> Mh1PipelineCursorT<Scalar>::state_view() const
{
    const std::size_t nodes = reverse_configured_
        ? reverse_plan_.graph.num_nodes : plan_.graph.num_nodes;
    if (in_reverse_
        || (reverse_configured_ && checkpoint_ == Checkpoint::forward_complete))
        return mh1_pipeline_reverse_state_view<Scalar>(workspace_, nodes,
            report_, reverse_checkpoint_);
    return mh1_pipeline_forward_state_view<Scalar>(
        workspace_, nodes, report_, checkpoint_);
}

// Compact own-state checksums of every valid field, reduced natively. The set
// also covers process-local resource generations: they are not logical state,
// but a read-only declaration on one must still detect same-session mutation.
template <typename Scalar>
std::map<std::string, pipeline_state::PipelineFieldSignature>
Mh1PipelineCursorT<Scalar>::field_signatures() const
{
    const std::size_t nodes = reverse_configured_
        ? reverse_plan_.graph.num_nodes : plan_.graph.num_nodes;
    const bool reverse_state = in_reverse_
        || (reverse_configured_ && checkpoint_ == Checkpoint::forward_complete);
    const auto state = reverse_state
        ? mh1_pipeline_reverse_state_view_impl<Scalar>(workspace_, nodes,
              report_, reverse_checkpoint_, true)
        : mh1_pipeline_forward_state_view_impl<Scalar>(
              workspace_, nodes, report_, checkpoint_, true);
    std::map<std::string, pipeline_state::PipelineFieldSignature> signatures;
    for (const auto& [name, field] : state.view.fields) {
        if (!field.valid)
            continue;
        signatures.emplace(
            name, pipeline_state::pipeline_field_signature(field));
    }
    return signatures;
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::reset()
{
    checkpoint_ = Checkpoint::initial;
    report_ = Mh1PipelineForwardReport{};
    report_.stage_timing_enabled = stage_timing_enabled_;
    reverse_report_ = Mh1PipelineReverseReport{};
    reverse_report_.stage_timing_enabled = stage_timing_enabled_;
    reverse_checkpoint_ = Mh1PipelineReverseCheckpoint::pending;
    in_reverse_ = false;
    failed_ = false;
    failed_checkpoint_.clear();
    // Replacements and their generations survive a reset; only the
    // per-evaluation served-transition record is cleared so an artifact that
    // already ran may be selected again for the next evaluation.
    consumed_transitions_.clear();
    launched_module_paths_ = {};
    preflight_module_paths_ = {};
    // The per-evaluation route record returns to its unevaluated state; the
    // prepared tables, the compact stream, and the admitted modules survive.
    auto& record = workspace_.factored_l0;
    record.forward_route = "legacy";
    record.forward_route_reason.clear();
    record.forward_route_requested = false;
    record.forward_route_evaluated = false;
    record.forward_route_nodes = 0;
    record.forward_route_edges = 0;
}

template <typename Scalar>
bool Mh1PipelineCursorT<Scalar>::has_candidate_topology() const
{
    return has_retained_candidate_topology(plan_);
}

// Rebuild the compact stream from the retained candidate topology and the
// geometry the plan currently holds. The topology is unchanged (the update
// path validates it elsewhere), so only count -> scan -> fill, the cutoff
// selection, and the unit directions/harmonics run. Both the host and device
// production branches call this: every evaluation starts from the current
// geometry, never from a previous evaluation's compact rows.
template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::compact_current_geometry()
{
    auto& graph = plan_.graph;
    workspace_.compact.ensure(
        graph.num_nodes, graph.candidate_edges, graph.harmonics_extent,
        plan_.tables[0].global_type_count);
    Mh1PipelineCompactTopologyT<Scalar> topology;
    topology.num_nodes = graph.num_nodes;
    topology.capacity = graph.candidate_edges;
    topology.node_types = graph.device != nullptr
        ? graph.device->node_types : graph.node_types;
    topology.num_neigh = graph.device != nullptr
        ? graph.device->candidate_num_neigh : graph.candidate_num_neigh;
    topology.sources = graph.device != nullptr
        ? graph.device->candidate_sources : graph.candidate_sources;
    topology.neigh_types = graph.device != nullptr
        ? graph.device->candidate_neigh_types : graph.candidate_neigh_types;
    if (graph.device != nullptr) {
        // The compact producer reads the vocabulary on the launch side: the
        // device table mirror owns that pointer in production.
        const auto* device_table = plan_.tables[0].device;
        if (device_table == nullptr)
            throw std::logic_error(
                "mh1 cursor: the device layer-0 table is not prepared");
        topology.global_types = device_table->global_types;
    } else {
        topology.global_types = plan_.tables[0].global_types;
    }
    topology.global_type_count = plan_.tables[0].global_type_count;
    topology.cutoff = workspace_.read_only_tables.cutoff;
    Mh1PipelineCompactGeometryT<Scalar> geometry;
    geometry.mode = cartesian_shifts_ ? Mh1PipelineCompactMode::cartesian_shifts
                                      : Mh1PipelineCompactMode::positions;
    geometry.positions = graph.positions;
    geometry.reference_positions = graph.reference_positions;
    geometry.reference_xyz = graph.reference_xyz;
    geometry.cell = graph.cell;
    geometry.inverse_cell = graph.inverse_cell;
    geometry.pbc = graph.pbc;
    compact_mh1_pipeline_graph(workspace_.compact, topology, geometry, false);
    graph.compact_prepared = true;
}

template <typename Scalar>
std::size_t Mh1PipelineCursorT<Scalar>::active_edges() const
{
    const bool forward_owned = plan_.storage != nullptr;
    const std::size_t nodes = forward_owned
        ? plan_.graph.num_nodes : reverse_plan_.graph.num_nodes;
    const std::size_t edges = forward_owned
        ? plan_.graph.num_edges : reverse_plan_.graph.num_edges;
    const auto& compact = workspace_.compact;
    if (!compact.ready || compact.evaluated_num_nodes != nodes)
        return edges;
    const auto offsets = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), compact.receiver_offsets);
    return static_cast<std::size_t>(offsets(nodes));
}

template <typename Scalar>
void Mh1PipelineCursorT<Scalar>::update_geometry(
    const double* positions, const std::size_t count,
    const double* cell, const double* inverse_cell,
    const double* reference_positions,
    const std::size_t reference_position_count,
    const double* reference_xyz,
    const std::size_t reference_xyz_count, const double volume,
    const bool cartesian_shifts)
{
    if (checkpoint_ != Checkpoint::initial || in_reverse_)
        throw std::logic_error(
            "mh1 cursor: update_geometry requires the initial checkpoint");
    auto& graph = plan_.graph;
    if (!has_retained_candidate_topology(plan_))
        throw std::logic_error(
            "mh1 cursor: the plan carries no geometry-update arrays");
    if (cell != nullptr && (!std::isfinite(volume) || !(volume > 0.0)))
        throw std::invalid_argument(
            "mh1 cursor: a cell update needs a positive finite volume");
    if (count != 3 * graph.num_nodes)
        throw std::invalid_argument(
            "mh1 cursor: update_geometry needs three components per node");
    auto& storage = *plan_.storage;
    if (storage.positions.size() != count)
        throw std::logic_error(
            "mh1 cursor: the stored positions extent changed");
    if (graph.candidate_edges != 0 && reference_xyz == nullptr
        && (cartesian_shifts != cartesian_shifts_
            || (cartesian_shifts && cell != nullptr
                && !std::equal(storage.cell.begin(), storage.cell.end(), cell))))
        throw std::invalid_argument(
            "mh1 cursor: switching geometry representation or changing the "
            "translation cell requires refreshed candidate vectors");
    std::copy(positions, positions + count, storage.positions.begin());
    if (reference_positions != nullptr) {
        if (reference_position_count != 3 * graph.num_nodes)
            throw std::invalid_argument(
                "mh1 cursor: reference_positions needs three components "
                "per node");
        if (storage.reference_positions.size() != reference_position_count)
            throw std::logic_error(
                "mh1 cursor: the stored reference positions extent changed");
        std::copy(reference_positions,
            reference_positions + reference_position_count,
            storage.reference_positions.begin());
    }
    if (reference_xyz != nullptr) {
        if (reference_xyz_count != 3 * graph.candidate_edges)
            throw std::invalid_argument(
                "mh1 cursor: reference_xyz needs three components per "
                "candidate edge");
        if (storage.reference_xyz.size() != reference_xyz_count)
            throw std::logic_error(
                "mh1 cursor: the stored reference xyz extent changed");
        std::copy(reference_xyz, reference_xyz + reference_xyz_count,
            storage.reference_xyz.begin());
    }
    if ((cell == nullptr) != (inverse_cell == nullptr))
        throw std::invalid_argument(
            "mh1 cursor: a geometry update needs both the cell and its "
            "inverse");
    if (cell != nullptr) {
        if (storage.cell.size() != 9 || storage.inverse_cell.size() != 9)
            throw std::logic_error(
                "mh1 cursor: the stored cell extents changed");
        reverse_plan_.volume = volume;
        std::copy(cell, cell + 9, storage.cell.begin());
        std::copy(inverse_cell, inverse_cell + 9,
            storage.inverse_cell.begin());
        if constexpr (!is_host_execution_space()) {
            auto& mirrors = storage.mirrors;
            const Kokkos::View<const double*, Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>
                cell_host(storage.cell.data(), storage.cell.size());
            const Kokkos::View<const double*, Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>
                inverse_host(
                    storage.inverse_cell.data(), storage.inverse_cell.size());
            Kokkos::deep_copy(mirrors.cell, cell_host);
            Kokkos::deep_copy(mirrors.inverse_cell, inverse_host);
            graph.cell = mirrors.cell.data();
            graph.inverse_cell = mirrors.inverse_cell.data();
        } else {
            graph.cell = storage.cell.data();
            graph.inverse_cell = storage.inverse_cell.data();
        }
    }
    if constexpr (!is_host_execution_space()) {
        auto& mirrors = storage.mirrors;
        const Kokkos::View<const double*, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>
            host(storage.positions.data(), storage.positions.size());
        Kokkos::deep_copy(mirrors.positions, host);
        graph.positions = mirrors.positions.data();
    } else {
        graph.positions = storage.positions.data();
    }
    if constexpr (!is_host_execution_space()) {
        auto& mirrors = storage.mirrors;
        if (reference_positions != nullptr) {
            const Kokkos::View<const double*, Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>
                reference_host(
                    storage.reference_positions.data(),
                    storage.reference_positions.size());
            Kokkos::deep_copy(mirrors.reference_positions, reference_host);
            graph.reference_positions = mirrors.reference_positions.data();
        }
        if (reference_xyz != nullptr) {
            const Kokkos::View<const double*, Kokkos::HostSpace,
                Kokkos::MemoryUnmanaged>
                reference_xyz_host(
                    storage.reference_xyz.data(),
                    storage.reference_xyz.size());
            Kokkos::deep_copy(mirrors.reference_xyz, reference_xyz_host);
            graph.reference_xyz = mirrors.reference_xyz.data();
        }
    } else {
        if (reference_positions != nullptr)
            graph.reference_positions = storage.reference_positions.data();
        if (reference_xyz != nullptr)
            graph.reference_xyz = storage.reference_xyz.data();
    }


    cartesian_shifts_ = cartesian_shifts;
    // The compact stream refreshes now so the active count is current before
    // (and without) an evaluation; the next evaluation rebuilds it again from
    // this same geometry, exactly as spec 3.4 requires.
    compact_current_geometry();
    // The graph, the workspace, and the reverse graph keep the candidate edge
    // extent: the reverse publication and the payload's directed-force rows
    // are candidate-indexed, and the compact stream's offsets carry the
    // active prefix.
    ensure_mh1_pipeline_factored_l0_scratch(
        workspace_, graph.num_nodes, graph.num_edges);
}

// Exactly two scalar widths exist (see mh1_pipeline_workspace.cpp).
template Mh1PipelineForwardPlanT<float> make_mh1_pipeline_forward_plan<float>(
    const Mh1PipelineForwardGraphT<float>&,
    const Mh1PipelineForwardEmbeddingProgramT<float>&,
    const Mh1PipelineForwardLayerTablesT<float>*);
template Mh1PipelineForwardPlanT<double> make_mh1_pipeline_forward_plan<double>(
    const Mh1PipelineForwardGraphT<double>&,
    const Mh1PipelineForwardEmbeddingProgramT<double>&,
    const Mh1PipelineForwardLayerTablesT<double>*);

template void prepare_mh1_pipeline_forward_plan<float>(
    Mh1PipelineWorkspaceT<float>&, Mh1PipelineForwardPlanT<float>&);
template void prepare_mh1_pipeline_forward_plan<double>(
    Mh1PipelineWorkspaceT<double>&, Mh1PipelineForwardPlanT<double>&);

template Mh1PipelineReversePlanT<float> make_mh1_pipeline_reverse_plan<float>(
    const Mh1PipelineReverseGraphT<float>&,
    const Mh1PipelineReverseLayerTablesT<float>*,
    const Mh1PipelineReverseLinearT<float>&, double);
template Mh1PipelineReversePlanT<double> make_mh1_pipeline_reverse_plan<double>(
    const Mh1PipelineReverseGraphT<double>&,
    const Mh1PipelineReverseLayerTablesT<double>*,
    const Mh1PipelineReverseLinearT<double>&, double);
template void prepare_mh1_pipeline_reverse_plan<float>(
    Mh1PipelineWorkspaceT<float>&, const Mh1PipelineForwardPlanT<float>&,
    Mh1PipelineReversePlanT<float>&);
template void prepare_mh1_pipeline_reverse_plan<double>(
    Mh1PipelineWorkspaceT<double>&, const Mh1PipelineForwardPlanT<double>&,
    Mh1PipelineReversePlanT<double>&);

template Mh1PipelineCursorStateT<float> mh1_pipeline_forward_state_view<float>(
    Mh1PipelineWorkspaceT<float>&, std::size_t,
    const Mh1PipelineForwardReport&, Mh1PipelineForwardCheckpoint);
template Mh1PipelineCursorStateT<double> mh1_pipeline_forward_state_view<double>(
    Mh1PipelineWorkspaceT<double>&, std::size_t,
    const Mh1PipelineForwardReport&, Mh1PipelineForwardCheckpoint);
template Mh1PipelineCursorStateT<float> mh1_pipeline_reverse_state_view<float>(
    Mh1PipelineWorkspaceT<float>&, std::size_t,
    const Mh1PipelineForwardReport&, Mh1PipelineReverseCheckpoint);
template Mh1PipelineCursorStateT<double> mh1_pipeline_reverse_state_view<double>(
    Mh1PipelineWorkspaceT<double>&, std::size_t,
    const Mh1PipelineForwardReport&, Mh1PipelineReverseCheckpoint);

template std::vector<std::pair<std::string, std::uint64_t>>
mh1_pipeline_forward_allocation_generations<float>(
    const Mh1PipelineWorkspaceT<float>&);
template std::vector<std::pair<std::string, std::uint64_t>>
mh1_pipeline_forward_allocation_generations<double>(
    const Mh1PipelineWorkspaceT<double>&);

template class Mh1PipelineCursorT<float>;
template class Mh1PipelineCursorT<double>;

} // namespace symmetrix::mh1_pipeline
