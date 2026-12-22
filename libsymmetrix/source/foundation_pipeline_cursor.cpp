#include "foundation_pipeline_cursor.hpp"
#include "device_backend.hpp"

#include "foundation_pipeline_packet.hpp"
#include "jit_mh0_stage_registry.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace symmetrix::foundation_pipeline {
namespace {

using pipeline_state::PipelineComparisonPolicy;
using pipeline_state::PipelineDeterminism;
using pipeline_state::PipelineFieldDType;
using pipeline_state::PipelineFieldView;
using pipeline_state::PipelineMemorySpace;
using pipeline_state::PipelineStateView;

const std::vector<std::string> two_layer = {
    "active_stream", "zbl", "r0_forward", "gemm_r0_forward",
    "m0_forward", "gemm_h1_forward", "r1_forward", "gemm_a1_forward",
    "m1_forward", "readout", "reverse_begin", "m1_reverse",
    "gemm_a1_reverse", "r1_reverse", "gemm_h1_reverse", "m0_reverse",
    "gemm_r0_reverse", "r0_reverse", "finalize"};
const std::vector<std::string> single_layer = {
    "active_stream", "zbl", "r0_forward", "gemm_r0_forward",
    "m0_forward", "gemm_h1_forward", "readout", "gemm_h1_reverse",
    "m0_reverse", "gemm_r0_reverse", "r0_reverse", "finalize"};
const std::vector<std::string> macefield = {
    "active_stream", "zbl", "r0_forward", "gemm_r0_forward",
    "m0_forward", "gemm_h1_product_forward", "field_composition",
    "gemm_h1_linear_up_forward", "r1_forward", "gemm_a1_forward",
    "m1_forward", "readout_scalar_forward", "readout", "reverse_begin",
    "m1_reverse", "gemm_a1_reverse", "r1_reverse",
    "gemm_h1_linear_up_reverse", "readout_scalar_adjoint_injection",
    "field_reverse", "gemm_h1_product_reverse", "m0_reverse",
    "gemm_r0_reverse", "r0_reverse", "finalize"};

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


// Task 7: the checkpoint one admitted MH0 stage artifact serves. The mapping
// is one-to-one and fixed by the compile-time stage ids; a stage absent from
// the route is rejected by the cursor before this table is consulted.
const char* foundation_stage_checkpoint_name(const int stage)
{
    switch (stage) {
    case 0: return "r0_forward";
    case 1: return "m0_forward";
    case 2: return "r1_forward";
    case 3: return "m1_forward";
    case 4: return "readout";
    case 5: return "m1_reverse";
    case 6: return "r1_reverse";
    case 7: return "m0_reverse";
    case 8: return "r0_reverse";
    }
    return nullptr;
}

Kokkos::View<double*> upload_doubles(
    const char* label, const std::vector<double>& values)
{
    if (values.empty())
        return {};
    Kokkos::View<double*> result(std::string(label), values.size());
    using HostView = Kokkos::View<const double*, Kokkos::HostSpace,
        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Kokkos::deep_copy(result, HostView(values.data(), values.size()));
    return result;
}

PipelineFieldDType dtype_of(const FoundationFieldType type)
{
    switch (type) {
    case FoundationFieldType::int32:
        return PipelineFieldDType::int32;
    case FoundationFieldType::float32:
        return PipelineFieldDType::float32;
    case FoundationFieldType::float64:
        return PipelineFieldDType::float64;
    }
    throw std::logic_error("Unknown Foundation field dtype.");
}

// A scalar arena's packet spec keeps its FP32 spelling; the evaluator's
// Precision decides the width the cursor actually holds.
template <typename Precision>
PipelineFieldDType dtype_for(const FoundationFieldType type)
{
    if (type == FoundationFieldType::float32
        && !std::is_same_v<Precision,float>)
        return PipelineFieldDType::float64;
    return dtype_of(type);
}

} // namespace

const std::vector<std::string>& foundation_pipeline_checkpoints(
    const FoundationPipelineRoute route)
{
    switch (route) {
    case FoundationPipelineRoute::two_layer:
        return two_layer;
    case FoundationPipelineRoute::single_layer:
        return single_layer;
    case FoundationPipelineRoute::macefield:
        return macefield;
    }
    throw std::logic_error("Unknown Foundation pipeline route.");
}

template <typename Precision>
FoundationPipelineCursor<Precision>::FoundationPipelineCursor(
    MACEKokkos<Precision>& evaluator,
    std::vector<double> xyz,
    std::vector<double> radii,
    std::vector<double> electric_field)
    : FoundationPipelineCursor(evaluator,
          upload_doubles("Foundation cursor xyz", xyz),
          upload_doubles("Foundation cursor radii", radii),
          Kokkos::View<const double*>(
              upload_doubles("Foundation cursor electric field", electric_field)))
{
}

template <typename Precision>
FoundationPipelineCursor<Precision>::FoundationPipelineCursor(
    MACEKokkos<Precision>& evaluator,
    Kokkos::View<double*> owned_xyz,
    Kokkos::View<double*> owned_radii,
    const Kokkos::View<const double*> electric_field)
    : FoundationPipelineCursor(evaluator,
          Kokkos::View<const double*>(owned_xyz),
          Kokkos::View<const double*>(owned_radii),
          electric_field,
          false)
{
    owned_xyz_ = std::move(owned_xyz);
    owned_radii_ = std::move(owned_radii);
}

template <typename Precision>
FoundationPipelineCursor<Precision>::FoundationPipelineCursor(
    MACEKokkos<Precision>& evaluator,
    const Kokkos::View<const double*> xyz,
    const Kokkos::View<const double*> radii,
    std::vector<double> electric_field)
    : FoundationPipelineCursor(evaluator, xyz, radii,
          Kokkos::View<const double*>(
              upload_doubles("Foundation cursor electric field", electric_field)),
          false)
{
}

template <typename Precision>
FoundationPipelineCursor<Precision>::FoundationPipelineCursor(
    MACEKokkos<Precision>& evaluator,
    const Kokkos::View<const double*> xyz,
    const Kokkos::View<const double*> radii,
    const Kokkos::View<const double*> electric_field,
    const bool adopt_active_evaluation)
    : evaluator_(evaluator),
      route_(evaluator.num_interactions == 1
          ? FoundationPipelineRoute::single_layer
          : evaluator.has_field_coupling
              ? FoundationPipelineRoute::macefield
              : FoundationPipelineRoute::two_layer),
      topology_(evaluator.foundation_pipeline_cursor_topology()),
      checkpoints_(foundation_pipeline_checkpoints(route_)),
      num_nodes_(static_cast<int>(evaluator.execution_prepared_node_types.extent(0))),
      num_edges_(static_cast<int>(evaluator.execution_prepared_neigh_indices.extent(0))),
      graph_generation_(evaluator.factorized_prepared_graph_generation),
      table_generation_(evaluator.foundation_pipeline_table_generation),
      positions_geometry_(
          evaluator.foundation_pipeline_positions_geometry_generation != 0
          && evaluator.foundation_pipeline_positions_geometry_generation
              == graph_generation_),
      xyz_(xyz),
      radii_(radii),
      electric_field_{electric_field}
{
    if (graph_generation_ == 0 || !evaluator.foundation_pipeline_ready())
        throw std::invalid_argument(
            "Foundation cursor requires an admitted complete stage set and prepared graph.");
    if (num_nodes_ <= 0)
        throw std::invalid_argument("Foundation cursor requires a nonempty graph.");
    if (route_ == FoundationPipelineRoute::single_layer
        && (!evaluator.single_layer_readout || evaluator.has_field_coupling))
        throw std::logic_error("Single-layer Foundation cursor route is inconsistent.");
    if (route_ == FoundationPipelineRoute::macefield
        && !evaluator.h1_affine_pre_linear_up())
        throw std::logic_error("MACEField cursor requires pre-linear-up H1 coupling.");
    const nlohmann::json route_model = {
        {"num_interactions", evaluator.num_interactions},
        {"single_layer_readout", evaluator.single_layer_readout},
    };
    for (const auto& stage_name : symmetrix::mh0::stage_order_for_model(route_model))
        stage_ids_.push_back(static_cast<int>(foundation_stage_index(stage_name)));
    for (const int stage : stage_ids_) {
        const auto& module = evaluator.foundation_pipeline_modules[stage];
        if (module == nullptr || !static_cast<bool>(*module))
            throw std::logic_error("Foundation cursor stage set is incomplete.");
    }
    if (route_ == FoundationPipelineRoute::macefield
        && electric_field_.extent(0) != 3)
        throw std::invalid_argument(
            "Foundation pipeline field evaluation requires a graph-level "
            "electric_field with shape (3,); a per-node electric field "
            "is not supported on the staged route.");
    if (route_ != FoundationPipelineRoute::macefield
        && electric_field_.extent(0) != 0)
        throw std::invalid_argument("Field-free Foundation cursor received a field.");
    if (!positions_geometry_ && !adopt_active_evaluation) {
        if (radii_.extent(0) != static_cast<std::size_t>(num_edges_)
            || xyz_.extent(0) != 3*radii_.extent(0))
            throw std::invalid_argument("Foundation cursor coordinate extents do not match its graph.");
    }
    evaluator.ensure_foundation_pipeline_workspace(num_nodes_, num_edges_);
    if (adopt_active_evaluation)
        evaluator.validate_foundation_pipeline_active_stream(graph_generation_, false);
    if (adopt_active_evaluation && route_ == FoundationPipelineRoute::macefield) {
        if (evaluator.electric_field_adj.extent(0) != 3)
            Kokkos::realloc(evaluator.electric_field_adj, 3);
        Kokkos::deep_copy(evaluator.factorized_execution_space,
            evaluator.electric_field_adj, 0.0);
    }
    if (adopt_active_evaluation) {
        position_ = 2;
        evaluation_started_ = true;
        external_completion_ = true;
        expected_active_epoch_ = evaluator.foundation_pipeline_active_epoch;
        report_.transitions.assign(checkpoints_.begin(), checkpoints_.begin()+2);
    }
}

template <typename Precision>
std::string FoundationPipelineCursor<Precision>::route_name() const
{
    switch (route_) {
    case FoundationPipelineRoute::two_layer:
        return "two_layer";
    case FoundationPipelineRoute::single_layer:
        return "single_layer";
    case FoundationPipelineRoute::macefield:
        return "macefield";
    }
    throw std::logic_error("Unknown Foundation pipeline route.");
}

template <typename Precision>
std::string FoundationPipelineCursor<Precision>::position() const
{
    return position_ == 0 ? "initial" : checkpoints_[position_-1];
}

template <typename Precision>
bool FoundationPipelineCursor<Precision>::finished() const noexcept
{
    return position_ == checkpoints_.size();
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::require_generations() const
{
    if (evaluator_.factorized_prepared_graph_generation != graph_generation_
        || evaluator_.foundation_pipeline_table_generation != table_generation_)
        throw std::logic_error(
            "Foundation cursor graph or stage tables changed; rebuild the cursor.");
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::require_current_generation() const
{
    require_generations();
    if (evaluation_started_
        && (evaluator_.foundation_pipeline_active_epoch != expected_active_epoch_
            || !evaluator_.foundation_pipeline_active_stream_valid))
        throw std::logic_error(
            "Foundation cursor state was replaced by another evaluation; reset or rebuild it.");
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::begin_evaluation()
{
    require_current_generation();
    evaluator_.prepare_mh0_state_policy_views();
    evaluator_.begin_factorized_production_evaluation();
    evaluator_.ensure_execution_result_capacity(num_nodes_,
        evaluator_.execution_prepared_num_feature_nodes, num_edges_);
    Kokkos::deep_copy(evaluator_.factorized_execution_space,
        evaluator_.node_forces, 0.0);
    evaluator_.begin_execution_parameter_gradients();
    if (route_ == FoundationPipelineRoute::macefield) {
        if (evaluator_.electric_field_adj.extent(0) != 3)
            Kokkos::realloc(evaluator_.electric_field_adj, 3);
        Kokkos::deep_copy(evaluator_.factorized_execution_space,
            evaluator_.electric_field_adj, 0.0);
    }
    results_reduced_ = false;
    polarization_.fill(0.0);
    evaluation_started_ = true;
}

template <typename Precision>
bool FoundationPipelineCursor<Precision>::selected(const std::string_view checkpoint) const
{
    return ((run_sequence_ && position_ < stop_position_) || !transition_consumed_)
        && !finished()
        && checkpoints_[position_] == checkpoint;
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::record_stage(const int stage)
{
    report_.launch_stage_ids.push_back(stage);
}

template <typename Precision>
int FoundationPipelineCursor<Precision>::route_stage_index(const std::string& stage) const
{
    if (stage.empty())
        throw std::invalid_argument(
            "a Foundation artifact stage name must be nonempty");
    const int id = static_cast<int>(foundation_stage_index(stage));
    if (std::find(stage_ids_.begin(), stage_ids_.end(), id) == stage_ids_.end())
        throw std::invalid_argument("stage '" + stage
            + "' is not an admitted artifact of the " + route_name()
            + " Foundation route");
    return id;
}

template <typename Precision>
const std::string& FoundationPipelineCursor<Precision>::stage_checkpoint(
    const int stage) const
{
    const char* name = foundation_stage_checkpoint_name(stage);
    if (name != nullptr) {
        const auto found = std::find(checkpoints_.begin(), checkpoints_.end(),
            name);
        if (found != checkpoints_.end())
            return *found;
    }
    throw std::logic_error("Foundation stage id " + std::to_string(stage)
        + " has no route checkpoint");
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::mark_consumed(const int stage)
{
    const std::string& checkpoint = stage_checkpoint(stage);
    if (std::find(consumed_transitions_.begin(), consumed_transitions_.end(),
            checkpoint) == consumed_transitions_.end())
        consumed_transitions_.push_back(checkpoint);
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::mark_stage_consumed(const int stage)
{
    mark_consumed(stage);
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::record_stage_launch(const int stage)
{
    if (stage < 0
        || static_cast<std::size_t>(stage) >= launched_module_paths_.size())
        throw std::logic_error(
            "Foundation cursor stage id is outside the admitted module array");
    launched_module_paths_[static_cast<std::size_t>(stage)] =
        module(stage).path();
}

template <typename Precision>
std::string FoundationPipelineCursor<Precision>::launched_module_path(
    const std::string& stage) const
{
    return launched_module_paths_[static_cast<std::size_t>(
        route_stage_index(stage))];
}

template <typename Precision>
std::vector<std::string> FoundationPipelineCursor<Precision>::artifact_coverage(
    const std::string& stage) const
{
    return {stage_checkpoint(route_stage_index(stage))};
}

template <typename Precision>
std::vector<std::string> FoundationPipelineCursor<Precision>::consumed_transitions(
    const std::string& stage) const
{
    const int id = route_stage_index(stage);
    if (finished())
        return {stage_checkpoint(id)};
    const std::string& checkpoint = stage_checkpoint(id);
    if (std::find(consumed_transitions_.begin(), consumed_transitions_.end(),
            checkpoint) == consumed_transitions_.end())
        return {};
    return {checkpoint};
}

template <typename Precision>
std::uint64_t FoundationPipelineCursor<Precision>::artifact_generation(
    const std::string& stage) const
{
    return artifact_generation_[static_cast<std::size_t>(
        route_stage_index(stage))];
}

template <typename Precision>
const symmetrix::execution::OperatorModule& FoundationPipelineCursor<Precision>::module(
    const int stage) const
{
    if (stage < 0
        || static_cast<std::size_t>(stage) >= replacement_modules_.size())
        throw std::logic_error(
            "Foundation cursor stage id is outside the admitted module array");
    if (replaced_[static_cast<std::size_t>(stage)])
        return *replacement_modules_[static_cast<std::size_t>(stage)];
    const auto& admitted = evaluator_.foundation_pipeline_modules[
        static_cast<std::size_t>(stage)];
    if (!admitted)
        throw std::logic_error(
            "Foundation cursor stage module is not admitted");
    return *admitted;
}

template <typename Precision>
std::uint64_t FoundationPipelineCursor<Precision>::swap_stage(
    const FoundationPipelineStageSwapRequest& request)
{
    require_current_generation();
    const int stage_id = route_stage_index(request.stage);
    const std::string& checkpoint = stage_checkpoint(stage_id);
    if (finished())
        throw std::logic_error("artifact '" + request.stage
            + "' already served '" + checkpoint
            + "'; the cursor is finished, so call reset() before selecting "
              "another candidate");
    const auto consumed = consumed_transitions(request.stage);
    if (!consumed.empty()) {
        std::string served;
        for (std::size_t index = 0; index < consumed.size(); ++index) {
            if (index != 0)
                served += ", ";
            served += "'" + consumed[index] + "'";
        }
        throw std::logic_error("artifact '" + request.stage
            + "' already served transition(s) " + served
            + " in this evaluation; call reset() before selecting another "
              "candidate");
    }
    auto candidate = load_foundation_pipeline_stage_candidate(evaluator_,
        request);
    if (evaluator_.use_foundation_adjoint_reuse()) {
        // The candidate descriptor carries launch metadata only; the access
        // contract travels on the request, which the loader already hash
        // checks against the compiled candidate.
        evaluator_.validate_foundation_reuse_access(request.stage,
            request.access,
            nlohmann::json::parse(
                candidate->foundation_stage_descriptor())
                .at("launch").value("alias_class", "disjoint"));
    }
    const auto& existing = module(stage_id);
    if (candidate->kind() != existing.kind()
        || candidate->threads_per_block() != existing.threads_per_block()
        || candidate->foundation_stage_descriptor()
            != existing.foundation_stage_descriptor())
        throw std::runtime_error("Foundation stage '" + request.stage
            + "' rejects a route/capability change; swap_stage preserves the "
              "access, launch, and topology contract (create a new session "
              "for a route change)");
    replacement_modules_[static_cast<std::size_t>(stage_id)] =
        std::move(candidate);
    replaced_[static_cast<std::size_t>(stage_id)] = true;
    ++artifact_generation_[static_cast<std::size_t>(stage_id)];
    return artifact_generation_[static_cast<std::size_t>(stage_id)];
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::finish_transition(const std::string_view checkpoint)
{
    if (!selected(checkpoint))
        throw std::logic_error(
            "Foundation cursor transition is out of route order: "
            + std::string(checkpoint));
    report_.transitions.emplace_back(checkpoint);
    ++position_;
    transition_consumed_ = true;
}

template <typename Precision>
std::int64_t FoundationPipelineCursor<Precision>::read_active_compact_edges() const
{
    if (!evaluator_.foundation_pipeline_active_stream_valid)
        return 0;
    const auto device_count = Kokkos::subview(
        evaluator_.foundation_pipeline_receiver_offsets, num_nodes_);
    const auto count =
        Kokkos::create_mirror_view(Kokkos::HostSpace(), device_count);
    Kokkos::deep_copy(evaluator_.factorized_execution_space, count, device_count);
    evaluator_.factorized_execution_space.fence("Foundation cursor active edge count");
    ++active_edge_count_reads_;
    // The stream's extent is the window's bound: the tiled walk allocates it
    // at the carving's largest tile, so the cursor's active count is that
    // capacity rather than the graph's whole-graph compact count (identical
    // on every untiled route).
    return static_cast<std::int64_t>(
        std::min<std::size_t>(static_cast<std::size_t>(count()),
            evaluator_.foundation_pipeline_active_neigh_indices.extent(0)));
}

template <typename Precision>
FoundationPipelineStep FoundationPipelineCursor<Precision>::step()
{
    require_current_generation();
    if (finished())
        throw std::out_of_range("Foundation cursor is finished.");
    const std::string checkpoint = checkpoints_[position_];
    transition_consumed_ = false;
    if (checkpoint == "active_stream") {
        begin_evaluation();
        evaluator_.prepare_foundation_pipeline_active_stream(num_nodes_, xyz_, radii_,
            positions_geometry_);
        expected_active_epoch_ = evaluator_.foundation_pipeline_active_epoch;

        finish_transition(checkpoint);
    } else if (checkpoint == "zbl") {
        if (evaluator_.alchemical_weights_active())
            evaluator_.zbl.template compute_ZBL_foundation_weighted<Precision>(
                evaluator_.factorized_execution_space, num_nodes_,
                evaluator_.foundation_pipeline_row_to_node,
                evaluator_.execution_prepared_node_types,
                evaluator_.execution_prepared_feature_types,
                evaluator_.atomic_numbers,
                evaluator_.foundation_pipeline_receiver_offsets,
                evaluator_.foundation_pipeline_active_neigh_indices,
                evaluator_.foundation_pipeline_geometry,
                evaluator_.foundation_pipeline_edge_weights,
                evaluator_.foundation_pipeline_node_weights,
                evaluator_.foundation_pipeline_directed_forces,
                evaluator_.node_energies, evaluator_.has_zbl);
        else
            evaluator_.zbl.template compute_ZBL_foundation<Precision>(
                evaluator_.factorized_execution_space, num_nodes_,
                evaluator_.foundation_pipeline_row_to_node,
                evaluator_.execution_prepared_node_types,
                evaluator_.execution_prepared_feature_types, evaluator_.atomic_numbers,
                evaluator_.foundation_pipeline_receiver_offsets,
                evaluator_.foundation_pipeline_active_neigh_indices,
                evaluator_.foundation_pipeline_geometry,
                evaluator_.foundation_pipeline_directed_forces,
                evaluator_.node_energies, evaluator_.has_zbl);
        evaluator_.begin_factorized_observation(num_nodes_, num_edges_);
        finish_transition(checkpoint);
    } else {
        evaluator_.execute_foundation_pipeline_impl(num_nodes_, electric_field_, this);
    }
    return {checkpoint};
}

template <typename Precision>
const FoundationPipelineReport& FoundationPipelineCursor<Precision>::run_all()
{
    require_current_generation();
    while (position_ < 2 && !finished())
        step();
    if (finished())
        return report_;
    run_sequence_ = true;
    stop_position_ = checkpoints_.size();
    transition_consumed_ = false;
    try {
        evaluator_.execute_foundation_pipeline_impl(num_nodes_, electric_field_, this);
    } catch (...) {
        run_sequence_ = false;
        stop_position_ = 0;
        throw;
    }
    run_sequence_ = false;
    stop_position_ = 0;
    if (!finished())
        throw std::logic_error(
            "Foundation pipeline sequence stopped before finalization at " + position());
    return report_;
}

template <typename Precision>
const FoundationPipelineReport& FoundationPipelineCursor<Precision>::run_until(
    const std::string& checkpoint)
{
    require_current_generation();
    const auto target = std::find(checkpoints_.begin(), checkpoints_.end(), checkpoint);
    if (target == checkpoints_.end())
        throw std::invalid_argument("Unknown Foundation pipeline checkpoint: " + checkpoint);
    const auto index = static_cast<std::size_t>(target-checkpoints_.begin())+1;
    if (index < position_)
        throw std::invalid_argument("Foundation cursor cannot move backward to " + checkpoint);
    while (position_ < std::min<std::size_t>(2, index))
        step();
    if (position_ >= index)
        return report_;
    run_sequence_ = true;
    stop_position_ = index;
    transition_consumed_ = false;
    try {
        evaluator_.execute_foundation_pipeline_impl(num_nodes_, electric_field_, this);
    } catch (...) {
        run_sequence_ = false;
        stop_position_ = 0;
        throw;
    }
    run_sequence_ = false;
    stop_position_ = 0;
    if (position_ != index)
        throw std::logic_error(
            "Foundation pipeline sequence stopped before checkpoint " + checkpoint
            + " at " + position());
    return report_;
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::reset()
{
    require_generations();
    position_ = 0;
    report_ = {};
    evaluation_started_ = false;
    external_completion_ = false;
    results_reduced_ = false;
    run_sequence_ = false;
    // Replacements and their generations survive a reset; only the
    // per-evaluation served-transition record is cleared, so a candidate may
    // be selected again for the next evaluation.
    consumed_transitions_.clear();
    launched_module_paths_ = {};
    polarization_.fill(0.0);
    if (route_ == FoundationPipelineRoute::macefield) {
        if (evaluator_.electric_field_adj.extent(0) != 3)
            Kokkos::realloc(evaluator_.electric_field_adj, 3);
        Kokkos::deep_copy(evaluator_.factorized_execution_space,
            evaluator_.electric_field_adj, 0.0);
    }
    expected_active_epoch_ = evaluator_.foundation_pipeline_active_epoch;
    evaluator_.foundation_pipeline_active_stream_valid = false;
    evaluator_.foundation_pipeline_active_completed_epoch = 0;
    // A walk abandoned before the finalize transition leaves the external
    // tile window set on the evaluator (the one-shot clear lives in the
    // finalize), so the reset must not carry it into the next evaluation.
    evaluator_.foundation_pipeline_tile_row_begin = 0;
    evaluator_.foundation_pipeline_tile_row_count = -1;
    evaluator_.foundation_pipeline_tile_edge_begin = 0;
    evaluator_.foundation_pipeline_tile_edge_count = -1;
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::update_geometry(
    const std::vector<double>& xyz, const std::vector<double>& radii)
{
    require_current_generation();
    if (evaluation_started_)
        throw std::logic_error(
            "Foundation cursor geometry update requires reset() before reuse.");
    if (xyz_.extent(0) != xyz.size() || radii_.extent(0) != radii.size())
        throw std::invalid_argument(
            "Foundation cursor geometry extents changed; rebuild the cursor.");
    if ((!xyz.empty() && owned_xyz_.data() == nullptr)
        || (!radii.empty() && owned_radii_.data() == nullptr))
        throw std::logic_error(
            "Foundation cursor geometry update requires an owning cursor.");
    const auto copy = [](const std::vector<double>& values,
                         Kokkos::View<double*>& view) {
        if (values.empty())
            return;
        using HostView = Kokkos::View<const double*, Kokkos::HostSpace,
            Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        Kokkos::deep_copy(view, HostView(values.data(), values.size()));
    };
    copy(xyz, owned_xyz_);
    copy(radii, owned_radii_);
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::poison_dynamic_outputs_for_testing()
{
    require_generations();
    if (position_ != 0 || evaluation_started_)
        throw std::logic_error("Dynamic-output poisoning requires a fresh cursor.");
    const auto poison = [this](auto& view) {
        using value_type = typename std::decay_t<decltype(view)>::value_type;
        Kokkos::deep_copy(evaluator_.factorized_execution_space, view,
            std::numeric_limits<value_type>::quiet_NaN());
    };
    poison(evaluator_.foundation_pipeline_phi0);
    poison(evaluator_.foundation_pipeline_a0);
    poison(evaluator_.foundation_pipeline_m0);
    poison(evaluator_.foundation_pipeline_h1);
    poison(evaluator_.foundation_pipeline_phi1);
    poison(evaluator_.foundation_pipeline_a1);
    poison(evaluator_.foundation_pipeline_m1);
    poison(evaluator_.foundation_pipeline_h1_adj);
    poison(evaluator_.foundation_pipeline_phi0_adj);
    poison(evaluator_.foundation_pipeline_a0_adj);
    poison(evaluator_.foundation_pipeline_m0_adj);
    poison(evaluator_.foundation_pipeline_phi1_adj);
    poison(evaluator_.foundation_pipeline_a1_adj);
    poison(evaluator_.foundation_pipeline_m1_adj);
    poison(evaluator_.foundation_pipeline_m0_scalar_adj);
    poison(evaluator_.foundation_pipeline_density_dot0);
    poison(evaluator_.foundation_pipeline_density_dot1);
    poison(evaluator_.foundation_pipeline_directed_forces);
    poison(evaluator_.node_energies);
    poison(evaluator_.atom_forces);
    poison(evaluator_.stress_tensor);
    poison(evaluator_.foundation_pipeline_h1_pre_field);
    poison(evaluator_.foundation_pipeline_h1_pre_linear_up);
    poison(evaluator_.foundation_pipeline_h1_pre_adj);
    poison(evaluator_.foundation_pipeline_h1_pre_product_adj);
    poison(evaluator_.foundation_pipeline_field_z);
    poison(evaluator_.foundation_pipeline_field_adj_z);
    poison(evaluator_.foundation_pipeline_field_adjoint_partial);
    poison(evaluator_.electric_field_adj);
    evaluator_.factorized_execution_space.fence("Foundation cursor test decoys");
}

template <typename Precision>
std::size_t FoundationPipelineCursor<Precision>::seat_adjoint_after_primal_for_testing(
    const std::string& adjoint)
{
    require_generations();
    if (position_ != 0 || evaluation_started_)
        throw std::logic_error("Adjoint reseating requires a fresh cursor.");
    Kokkos::View<Precision*>* primal = nullptr;
    Kokkos::View<Precision*>* target = nullptr;
    if (adjoint == "a0_adj") {
        primal = &evaluator_.foundation_pipeline_a0;
        target = &evaluator_.foundation_pipeline_a0_adj;
    } else if (adjoint == "a1_adj") {
        primal = &evaluator_.foundation_pipeline_a1;
        target = &evaluator_.foundation_pipeline_a1_adj;
    } else {
        throw std::invalid_argument("Unknown adjoint field: " + adjoint);
    }
    const std::size_t extent = primal->extent(0);
    if (extent == 0 || target->extent(0) != extent
        || target->data() == primal->data())
        throw std::logic_error(
            "Adjoint reseating requires a retained, distinct adjoint slab.");
    // Subviews share the allocation, so it outlives this cursor for as long
    // as the evaluator's rebound views reference it.
    Kokkos::View<Precision*> seating("foundation adjoint seating", 2 * extent);
    *primal = Kokkos::subview(
        seating, std::pair<std::size_t, std::size_t>(0, extent));
    *target = Kokkos::subview(
        seating, std::pair<std::size_t, std::size_t>(extent, 2 * extent));
    return extent * sizeof(Precision);
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::capture_retained_state()
{
    require_current_generation();
    if (!evaluator_.foundation_pipeline_active_stream_valid
        || evaluator_.foundation_pipeline_active_completed_epoch
            != evaluator_.foundation_pipeline_active_epoch)
        throw std::invalid_argument(
            "Retained Foundation state requires a completed production evaluation.");
    position_ = checkpoints_.size();
    expected_active_epoch_ = evaluator_.foundation_pipeline_active_epoch;
    report_ = {};
    report_.transitions = checkpoints_;
    evaluation_started_ = true;
    external_completion_ = true;
    results_reduced_ = false;
}

template <typename Precision>
void FoundationPipelineCursor<Precision>::complete_evaluation()
{
    if (!external_completion_)
        evaluator_.complete_factorized_prepared_evaluation(graph_generation_);
}

template <typename Precision>
bool FoundationPipelineCursor<Precision>::completed() const
{
    return evaluation_started_ && finished()
        && evaluator_.foundation_pipeline_active_stream_valid
        && evaluator_.foundation_pipeline_active_completed_epoch
            == expected_active_epoch_
        && (external_completion_
            || evaluator_.factorized_completed_evaluation_graph_generation
                == graph_generation_);
}

template <typename Precision>
FoundationPipelineReducedResult FoundationPipelineCursor<Precision>::reduce_results(
    const double volume)
{
    require_current_generation();
    if (!completed())
        throw std::logic_error("Foundation result reduction requires a completed cursor.");
    if (!std::isfinite(volume) || !(volume > 0.0))
        throw std::invalid_argument("Foundation stress reduction requires a positive finite volume.");
    evaluator_.reduce_foundation_pipeline_atom_forces(graph_generation_);
    evaluator_.reduce_foundation_pipeline_stress(volume, graph_generation_);
    const auto queue_copy = [&](const auto& view, std::vector<double>& out,
                                const std::size_t count) {
        out.resize(count);
        if (count == 0)
            return;
        Kokkos::View<double*, Kokkos::HostSpace,
            Kokkos::MemoryTraits<Kokkos::Unmanaged>> host(out.data(), count);
        Kokkos::deep_copy(
            evaluator_.factorized_execution_space,
            host,
            Kokkos::subview(view, Kokkos::make_pair(std::size_t(0), count)));
    };
    FoundationPipelineReducedResult result;
    queue_copy(evaluator_.node_energies, result.node_energies,
        evaluator_.node_energies.extent(0));
    queue_copy(evaluator_.atom_forces, result.atom_forces,
        evaluator_.atom_forces.extent(0));
    queue_copy(evaluator_.stress_tensor, result.stress,
        evaluator_.stress_tensor.extent(0));
    if (route_ == FoundationPipelineRoute::macefield)
        queue_copy(evaluator_.electric_field_adj, result.electric_field_adj,
            evaluator_.electric_field_adj.extent(0));
    evaluator_.factorized_execution_space.fence("Foundation cursor result readback");
    if (route_ == FoundationPipelineRoute::macefield) {
        result.polarization.resize(3);
        for (int component = 0; component < 3; ++component) {
            polarization_[component] = -result.electric_field_adj[component]/volume;
            result.polarization[component] = polarization_[component];
        }
    } else {
        polarization_.fill(0.0);
    }
    results_reduced_ = true;
    return result;
}

template <typename Precision>
FoundationPipelineSegmentedResult
FoundationPipelineCursor<Precision>::reduce_segmented_results(
    const std::span<const std::int64_t> atom_offsets,
    const std::span<const double> volumes,
    const std::span<const double> field_volumes)
{
    require_current_generation();
    if (!completed())
        throw std::logic_error(
            "Foundation segmented result reduction requires a completed cursor.");
    evaluator_.reduce_foundation_pipeline_atom_forces(graph_generation_);
    const bool compute_stress = !volumes.empty();
    if (compute_stress)
        evaluator_.reduce_foundation_pipeline_segmented_stress(
            atom_offsets, volumes, graph_generation_);
    const bool compute_polarization =
        route_ == FoundationPipelineRoute::macefield && !field_volumes.empty();
    if (compute_polarization) {
        if (atom_offsets.size() != field_volumes.size()+1)
            throw std::invalid_argument(
                "Segmented polarization volumes do not match atom offsets.");
        for (const double volume : field_volumes)
            if (!std::isfinite(volume) || !(volume > 0.0))
                throw std::invalid_argument(
                    "Segmented polarization requires positive finite volumes.");
        evaluator_.reduce_foundation_pipeline_segmented_field_adj(
            atom_offsets, graph_generation_);
    }
    const auto queue_copy = [&](const auto& view, std::vector<double>& out,
                                const std::size_t count) {
        out.resize(count);
        if (count == 0)
            return;
        Kokkos::View<double*, Kokkos::HostSpace,
            Kokkos::MemoryTraits<Kokkos::Unmanaged>> host(out.data(), count);
        Kokkos::deep_copy(
            evaluator_.factorized_execution_space,
            host,
            Kokkos::subview(view, Kokkos::make_pair(std::size_t(0), count)));
    };
    FoundationPipelineSegmentedResult result;
    queue_copy(evaluator_.node_energies, result.node_energies,
        static_cast<std::size_t>(num_nodes_));
    queue_copy(evaluator_.atom_forces, result.atom_forces,
        3*static_cast<std::size_t>(num_nodes_));
    if (compute_stress)
        queue_copy(evaluator_.stress_tensor, result.stresses,
            9*volumes.size());
    std::vector<double> field_adjs;
    if (compute_polarization)
        queue_copy(evaluator_.foundation_pipeline_segmented_field_adj,
            field_adjs, 3*field_volumes.size());
    evaluator_.factorized_execution_space.fence(
        "Foundation cursor segmented result readback");
    if (compute_polarization) {
        result.polarizations.resize(3*field_volumes.size());
        for (std::size_t graph = 0; graph < field_volumes.size(); ++graph)
            for (int component = 0; component < 3; ++component)
                result.polarizations[3*graph+component] =
                    -field_adjs[3*graph+component]/field_volumes[graph];
    }
    results_reduced_ = true;
    return result;
}

template <typename Precision>
PipelineStateView FoundationPipelineCursor<Precision>::state_view() const
{
    require_current_generation();
    PipelineStateView state;
    state.backend = build_backend_name();
    state.checkpoint = position();
    const auto reached = [this](const std::string& checkpoint) {
        return std::find(checkpoints_.begin(), checkpoints_.end(), checkpoint)
            < checkpoints_.begin()+position_;
    };
    const auto add_policy = [this, &reached](PipelineFieldView& field, const std::string& name) {
        const bool two_layer = route_ != FoundationPipelineRoute::single_layer;
        const bool atomic = name == "node_energies" || name == "directed_forces"
            || (name == "h1_adj" && two_layer);
        const bool dependent = name == "m0_adj" || name == "a0_adj"
            || name == "phi0_adj" || name == "density_dot0"
            || name == "density_dot1" || name == "h1_pre_adj"
            || name == "h1_pre_product_adj" || name == "field_adj_z"
            || name.rfind("field_adj_z[", 0) == 0
            || (name.rfind("field_z[", 0) == 0 && reached("field_reverse"))
            || name == "field_adjoint_partial";
        field.determinism = atomic ? PipelineDeterminism::atomic
            : dependent ? PipelineDeterminism::atomic_dependent
                        : PipelineDeterminism::deterministic;
        field.exact = field.determinism == PipelineDeterminism::deterministic;
        field.declared_policies["host"] = PipelineComparisonPolicy{0.0, 0.0};
        if (name == "h1_adj" && two_layer)
            field.declared_policies["sm_120"] = PipelineComparisonPolicy{7.0e-6, 7.0};
        else if (name == "directed_forces")
            field.declared_policies["sm_120"] = two_layer
                ? PipelineComparisonPolicy{1.0e-5, 1.0}
                : PipelineComparisonPolicy{1.0e-6, 4.0e-2};
        else if (atomic)
            field.declared_policies["sm_120"] = PipelineComparisonPolicy{1.0e-9, 1.0e-9};
        else if (dependent)
            field.declared_policies["sm_120"] = PipelineComparisonPolicy{1.0e-4, 1.0e-3};
        else
            field.declared_policies["sm_120"] = PipelineComparisonPolicy{0.0, 0.0};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        // The sm_120 declarations are the CUDA reference; the runtime's own
        // backend name carries the same policy so either side of the
        // binding resolves it. On sm_120 the assignment rewrites an equal
        // value into the same key and changes nothing.
        field.declared_policies[build_backend_name()] =
            field.declared_policies.at("sm_120");
#endif
    };
    // The compact edge count sizes the reported logical extent of every
    // edge-indexed field, so it is read here and nowhere else: a walk that
    // never captures a state pays no device-to-host readback.
    const std::int64_t active_compact_edges = read_active_compact_edges();
    const auto add = [this, &state, &add_policy, active_compact_edges](
        const std::string& name, const auto& view, const bool valid,
        const bool absent = false) {
        const auto* spec = foundation_field_spec(name);
        if (spec == nullptr)
            throw std::logic_error("Unknown Foundation state field: " + name);
        // The tiled walk's row slabs are allocated at the tile, so a field
        // whose extent rides the row slabs reports the tile's row count;
        // the node-indexed and per-edge fields keep the graph extents.
        const bool row_slab = spec->extent == FoundationFieldExtent::nodes_times_phi0
            || spec->extent == FoundationFieldExtent::nodes_times_a0
            || spec->extent == FoundationFieldExtent::nodes_times_m0
            || spec->extent == FoundationFieldExtent::nodes_times_phi1
            || spec->extent == FoundationFieldExtent::nodes_times_m1;
        const std::size_t slab_nodes =
            evaluator_.foundation_pipeline_tile_row_capacity > 0
            ? std::min<std::size_t>(num_nodes_,
                evaluator_.foundation_pipeline_tile_row_capacity)
            : num_nodes_;
        const auto active = absent ? 0 : foundation_field_logical_elements(*spec,
            row_slab ? slab_nodes : num_nodes_,
            active_compact_edges, evaluator_.atomic_numbers_host.size(),
            evaluator_.num_active_types,
            evaluator_.foundation_pipeline_phi_components_per_node,
            static_cast<std::size_t>(topology_.edge_harmonics),
            static_cast<std::size_t>(evaluator_.num_LM),
            topology_.channels, topology_.r0_basis);
        if (!absent && active > view.extent(0))
            throw std::logic_error(
                "Foundation state field '" + name + "' logical extent "
                + std::to_string(active) + " exceeds its allocation "
                + std::to_string(view.extent(0)) + ".");
        PipelineFieldView field;
        field.name = name;
        field.dtype = dtype_for<Precision>(spec->type);
        field.space = is_host_execution_space() ? PipelineMemorySpace::host
                                                : PipelineMemorySpace::device;
        field.shape = {static_cast<std::int64_t>(active)};
        field.active_elements = active;
        field.capacity_elements = absent ? 0 : view.extent(0);
        field.item_stride_bytes = pipeline_state::pipeline_dtype_size(field.dtype);
        field.data = absent || view.extent(0) == 0 ? nullptr : view.data();
        field.valid = valid && !absent;
        field.exact = spec->type == FoundationFieldType::int32;
        field.finite_required = spec->type != FoundationFieldType::int32;
        add_policy(field, name);
        state.fields.emplace(name, std::move(field));
    };
    const bool active = reached("active_stream");
    add("row_to_node", evaluator_.foundation_pipeline_row_to_node, active);
    add("node_to_row", evaluator_.foundation_pipeline_node_to_row, active);
    add("node_types", evaluator_.execution_prepared_node_types, active);
    add("type_to_active", evaluator_.type_to_active, active);
    add("receiver_offsets", evaluator_.foundation_pipeline_receiver_offsets, active);
    add("neighbor_offsets", evaluator_.foundation_pipeline_neighbor_offsets, active);
    add("neigh_indices", evaluator_.foundation_pipeline_active_neigh_indices, active);
    add("source_rows", evaluator_.foundation_pipeline_source_rows, active);
    add("pair_types", evaluator_.foundation_pipeline_pair_types, active);
    add("original_edges", evaluator_.foundation_pipeline_original_edges, active);
    const bool weighted = evaluator_.alchemical_weights_active();
    // Absent before the compact stream is built or while weights are inactive:
    // the compact weight views are allocated when active_stream runs.
    add("edge_weights", evaluator_.foundation_pipeline_edge_weights,
        active && weighted, !(active && weighted));
    add("node_weights", evaluator_.foundation_pipeline_node_weights,
        active && weighted, !(active && weighted));
    add("geometry", evaluator_.foundation_pipeline_geometry, active);
    add("r0_spline_intervals", evaluator_.foundation_pipeline_r0_spline_intervals, active);
    add("r0_spline_coordinates", evaluator_.foundation_pipeline_r0_spline_coordinates, active);
    add("r1_spline_intervals", evaluator_.foundation_pipeline_r1_spline_intervals, active,
        route_ == FoundationPipelineRoute::single_layer);
    add("r1_spline_coordinates", evaluator_.foundation_pipeline_r1_spline_coordinates, active,
        route_ == FoundationPipelineRoute::single_layer);
    add("inverse_density0", evaluator_.foundation_pipeline_inverse_density0, active);
    add("inverse_density1", evaluator_.foundation_pipeline_inverse_density1, active,
        route_ == FoundationPipelineRoute::single_layer);
    const bool zbl = reached("zbl");
    const bool reuse = evaluator_.use_foundation_adjoint_reuse();
    const bool two_layer = route_ != FoundationPipelineRoute::single_layer;
    const auto primal_valid = [&reuse, &reached] (const char* rebind) {
        return !reuse || !reached(rebind);
    };
    add("directed_forces", evaluator_.foundation_pipeline_directed_forces, zbl);
    add("node_energies", evaluator_.node_energies, zbl);
    add("phi0", evaluator_.foundation_pipeline_phi0, reached("r0_forward")
        && primal_valid("gemm_r0_reverse"));
    add("a0", evaluator_.foundation_pipeline_a0, reached("gemm_r0_forward")
        && primal_valid("m0_reverse"));
    add("m0", evaluator_.foundation_pipeline_m0, reached("m0_forward")
        && primal_valid(two_layer ? "reverse_begin" : "gemm_h1_reverse"));
    const bool h1_forward = route_ == FoundationPipelineRoute::macefield
        ? reached("gemm_h1_linear_up_forward") : reached("gemm_h1_forward");
    const char* h1_rebind = route_ == FoundationPipelineRoute::macefield
        ? "gemm_h1_product_reverse" : "gemm_h1_reverse";
    add("h1", evaluator_.foundation_pipeline_h1, h1_forward
        && (!two_layer || primal_valid(h1_rebind)));
    add("phi1", evaluator_.foundation_pipeline_phi1, reached("r1_forward")
        && primal_valid("gemm_a1_reverse"), !two_layer);
    add("a1", evaluator_.foundation_pipeline_a1, reached("gemm_a1_forward")
        && primal_valid("m1_reverse"), !two_layer);
    add("m1", evaluator_.foundation_pipeline_m1, reached("m1_forward"), !two_layer);
    add("phi0_adj", evaluator_.foundation_pipeline_phi0_adj,
        reached("gemm_r0_reverse"));
    add("a0_adj", evaluator_.foundation_pipeline_a0_adj, reached("m0_reverse"));
    add("m0_adj", evaluator_.foundation_pipeline_m0_adj,
        route_ == FoundationPipelineRoute::macefield
            ? reached("gemm_h1_product_reverse") : reached("gemm_h1_reverse"));
    add("h1_adj", evaluator_.foundation_pipeline_h1_adj,
        two_layer ? reached("reverse_begin") : reached("readout"));
    add("phi1_adj", evaluator_.foundation_pipeline_phi1_adj,
        reached("gemm_a1_reverse"), !two_layer);
    add("a1_adj", evaluator_.foundation_pipeline_a1_adj,
        reached("m1_reverse"), !two_layer);
    add("m1_adj", evaluator_.foundation_pipeline_m1_adj, reached("readout"), !two_layer);
    add("m0_scalar_adj", evaluator_.foundation_pipeline_m0_scalar_adj, reached("readout"));
    add("density_dot0", evaluator_.foundation_pipeline_density_dot0,
        reached("m0_reverse"));
    add("density_dot1", evaluator_.foundation_pipeline_density_dot1,
        reached("m1_reverse"), !two_layer);
    if (route_ == FoundationPipelineRoute::macefield) {
        const auto extra = [this, &state, &add_policy](const std::string& name,
            const auto& view, const bool valid, std::int64_t logical_elements = -1) {
            PipelineFieldView field;
            field.name = name;
            field.dtype = dtype_for<Precision>(FoundationFieldType::float32);
            field.space = is_host_execution_space() ? PipelineMemorySpace::host
                                                    : PipelineMemorySpace::device;
            if (logical_elements < 0)
                logical_elements = static_cast<std::int64_t>(num_nodes_)
                    *evaluator_.num_LM*topology_.channels;
            field.shape = {logical_elements};
            field.active_elements = logical_elements;
            field.capacity_elements = view.extent(0);
            field.item_stride_bytes =
                pipeline_state::pipeline_dtype_size(field.dtype);
            field.data = view.extent(0) == 0 ? nullptr : view.data();
            field.valid = valid;
            field.finite_required = true;
            add_policy(field, name);
            state.fields.emplace(name, std::move(field));
        };
        extra("h1_pre_field", evaluator_.foundation_pipeline_h1_pre_field,
            reached("gemm_h1_product_forward"));
        extra("h1_pre_linear_up", evaluator_.foundation_pipeline_h1_pre_linear_up,
            reached("field_composition"));
        extra("h1_pre_adj", evaluator_.foundation_pipeline_h1_pre_adj,
            reached("gemm_h1_linear_up_reverse"));
        extra("h1_pre_product_adj", evaluator_.foundation_pipeline_h1_pre_product_adj,
            reached("field_reverse"));
        const auto path_stride = evaluator_.foundation_pipeline_workspace_capacity_nodes
            * (2*evaluator_.L_max+1)*topology_.channels;
        for (int path = 0; path < evaluator_.num_field_paths; ++path) {
            const auto view = Kokkos::subview(evaluator_.foundation_pipeline_field_z,
                Kokkos::pair(path*path_stride, (path+1)*path_stride));
            extra("field_z["+std::to_string(path)+"]", view,
                reached("field_composition"),
                static_cast<std::int64_t>(num_nodes_)
                    * (2*evaluator_.field_path_input_l[path]+1)*topology_.channels);
        }
        for (int path = 0; path < evaluator_.num_field_paths; ++path) {
            const auto view = Kokkos::subview(evaluator_.foundation_pipeline_field_adj_z,
                Kokkos::pair(path*path_stride, (path+1)*path_stride));
            extra("field_adj_z["+std::to_string(path)+"]", view,
                reached("field_reverse"),
                static_cast<std::int64_t>(num_nodes_)
                    * (2*evaluator_.field_path_input_l[path]+1)*topology_.channels);
        }
    }
    const auto add_result = [this, &state](const std::string& name,
        const auto& view, const bool valid, const double atol, const double rtol) {
        PipelineFieldView field;
        field.name = name;
        field.dtype = PipelineFieldDType::float64;
        field.space = is_host_execution_space() ? PipelineMemorySpace::host
                                                : PipelineMemorySpace::device;
        field.shape = {static_cast<std::int64_t>(view.extent(0))};
        field.active_elements = view.extent(0);
        field.capacity_elements = view.extent(0);
        field.item_stride_bytes = sizeof(double);
        field.data = view.extent(0) == 0 ? nullptr : view.data();
        field.valid = valid;
        field.finite_required = true;
        field.determinism = PipelineDeterminism::atomic_dependent;
        field.declared_policies["host"] = PipelineComparisonPolicy{0.0, 0.0};
        field.declared_policies["sm_120"] = PipelineComparisonPolicy{atol, rtol};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        field.declared_policies[build_backend_name()] =
            PipelineComparisonPolicy{atol, rtol};
#endif
        state.fields.emplace(name, std::move(field));
    };
    add_result("atom_forces", evaluator_.atom_forces, results_reduced_, 1.0e-5, 1.0e-4);
    add_result("stress", evaluator_.stress_tensor, results_reduced_, 1.0e-5, 1.0e-4);
    if (route_ == FoundationPipelineRoute::macefield) {
        add_result("field_adjoint_partial",
            evaluator_.foundation_pipeline_field_adjoint_partial,
            reached("field_reverse"), 1.0e-4, 1.0e-3);
        add_result("electric_field_adj", evaluator_.electric_field_adj,
            reached("field_reverse"), 1.0e-5, 1.0e-4);
        PipelineFieldView polarization;
        polarization.name = "polarization";
        polarization.dtype = PipelineFieldDType::float64;
        polarization.space = PipelineMemorySpace::host;
        polarization.shape = {3};
        polarization.active_elements = 3;
        polarization.capacity_elements = 3;
        polarization.item_stride_bytes = sizeof(double);
        polarization.data = polarization_.data();
        polarization.valid = results_reduced_;
        polarization.finite_required = true;
        polarization.determinism = PipelineDeterminism::atomic_dependent;
        polarization.declared_policies["host"] = PipelineComparisonPolicy{0.0, 0.0};
        polarization.declared_policies["sm_120"] = PipelineComparisonPolicy{2.0e-7, 1.0e-4};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        polarization.declared_policies[build_backend_name()] =
            PipelineComparisonPolicy{2.0e-7, 1.0e-4};
#endif
        state.fields.emplace("polarization", std::move(polarization));
    }
    const auto declare_alias_pair = [&state](const std::string& first,
                                             const std::string& second) {
        auto left = state.fields.find(first);
        auto right = state.fields.find(second);
        if (left == state.fields.end() || right == state.fields.end()
            || left->second.data == nullptr || right->second.data == nullptr)
            return;
        const std::string group = first+"|"+second;
        const bool exact = left->second.data == right->second.data
            && left->second.item_stride_bytes == right->second.item_stride_bytes
            && left->second.capacity_elements == right->second.capacity_elements;
        left->second.alias_group = right->second.alias_group = group;
        left->second.alias_relation = right->second.alias_relation =
            exact ? "exact" : "disjoint";
        if (exact) {
            // One directed link represents the pair; both members carry the
            // group relation and the shared validator forbids mutual links.
            right->second.exact_alias_of = first;
        }
    };
    declare_alias_pair("phi0", "phi0_adj");
    declare_alias_pair("a0", "a0_adj");
    if (route_ == FoundationPipelineRoute::single_layer) {
        declare_alias_pair("m0", "m0_adj");
        // The fused readout reads h1 while writing h1_adj under a disjoint
        // access contract, so this pair deliberately remains retained.
        declare_alias_pair("h1", "h1_adj");
    } else {
        declare_alias_pair("a1", "a1_adj");
        declare_alias_pair("phi1", "phi1_adj");
        declare_alias_pair("m0", "h1_adj");
        declare_alias_pair("h1", "m0_adj");
        declare_alias_pair("m1", "m1_adj");
    }
    return state;
}

template <typename Precision>
std::map<std::string, pipeline_state::PipelineFieldSignature>
FoundationPipelineCursor<Precision>::field_signatures() const
{
    std::map<std::string, pipeline_state::PipelineFieldSignature> result;
    for (const auto& [name, field] : state_view().fields)
        if (field.valid)
            result.emplace(name, pipeline_state::pipeline_field_signature(field));
    return result;
}

} // namespace symmetrix::foundation_pipeline

template <typename Precision>
void MACEKokkos<Precision>::foundation_pipeline_begin(
    const int num_nodes, Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r, const bool positions_geometry)
{
    prepare_foundation_pipeline_active_stream(num_nodes, xyz, r, positions_geometry);
    if (alchemical_weights_active())
        zbl.template compute_ZBL_foundation_weighted<Precision>(factorized_execution_space, num_nodes,
            foundation_pipeline_row_to_node, execution_prepared_node_types,
            execution_prepared_feature_types,
            atomic_numbers, foundation_pipeline_receiver_offsets,
            foundation_pipeline_active_neigh_indices, foundation_pipeline_geometry,
            foundation_pipeline_edge_weights, foundation_pipeline_node_weights,
            foundation_pipeline_directed_forces, node_energies, has_zbl);
    else
        zbl.template compute_ZBL_foundation<Precision>(factorized_execution_space, num_nodes,
            foundation_pipeline_row_to_node, execution_prepared_node_types,
            execution_prepared_feature_types,
            atomic_numbers, foundation_pipeline_receiver_offsets,
            foundation_pipeline_active_neigh_indices, foundation_pipeline_geometry,
            foundation_pipeline_directed_forces, node_energies, has_zbl);
}

template void MACEKokkos<float>::foundation_pipeline_begin(
    int, Kokkos::View<const double*>, Kokkos::View<const double*>, bool);
template void MACEKokkos<double>::foundation_pipeline_begin(
    int, Kokkos::View<const double*>, Kokkos::View<const double*>, bool);

// The whole-module evaluator is bound twice; the staged cursor follows it.
template class symmetrix::foundation_pipeline::FoundationPipelineCursor<float>;
template class symmetrix::foundation_pipeline::FoundationPipelineCursor<double>;
