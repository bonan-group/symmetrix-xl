#pragma once

// Step-addressable MH0 Foundation evaluation. The numerical kernels remain in
// mace_kokkos_foundation_pipeline.cpp; this cursor owns route position,
// completion, and evaluator-owned logical result buffers.

#include "mace_kokkos.hpp"
#include "pipeline_state.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace symmetrix::foundation_pipeline {

enum class FoundationPipelineRoute { two_layer, single_layer, macefield };

struct FoundationPipelineTopology {
    int channels = 0;
    int r0_basis = 0;
    int edge_harmonics = 0;
    int source_harmonics = 0;
    int readout_hidden = 0;
    int r1_outputs = 0;
};

struct FoundationPipelineStep {
    std::string checkpoint;
};

struct FoundationPipelineReport {
    std::vector<std::string> transitions;
    std::vector<int> launch_stage_ids;
};

struct FoundationPipelineReducedResult {
    std::vector<double> node_energies;
    std::vector<double> atom_forces;
    std::vector<double> stress;
    std::vector<double> electric_field_adj;
    std::vector<double> polarization;
    std::vector<double> polarizability;
    std::vector<double> becs;
};

struct FoundationPipelineSegmentedResult {
    std::vector<double> node_energies;
    std::vector<double> atom_forces;
    std::vector<double> stresses;
    std::vector<double> polarizations;
};

// One candidate MH0 stage artifact offered to `swap_stage`. The candidate was
// compiled by the production single-stage compiler; this struct carries only
// the identity the transactional loader must re-validate before replacing one
// cursor-owned module. Model identity (`model_file_sha256`,
// `native_source_content_sha256`) and the access hash are checked again so a
// caller cannot substitute an artifact from another model or access contract.
struct FoundationPipelineStageSwapRequest {
    std::string stage;
    std::string path;
    std::string artifact_id;
    std::string stage_fingerprint;
    std::string cache_key;
    std::string cubin_sha256;
    std::string target;
    std::string variant;
    std::string access;
    std::string access_sha256;
    std::string model_file_sha256;
    std::string native_source_content_sha256;
    std::string profile;
    bool source_free = false;
};

// Load one candidate MH0 stage artifact against this evaluator's model-fixed
// identity. Nothing evaluator-owned is mutated: a failed load leaves the
// admitted bundle, the model tables, and the generations untouched.
template <typename Precision>
std::unique_ptr<symmetrix::execution::OperatorModule>
load_foundation_pipeline_stage_candidate(
    MACEKokkos<Precision>& evaluator,
    const FoundationPipelineStageSwapRequest& request);

template <typename Precision>
class FoundationPipelineCursor {
public:
    FoundationPipelineCursor(
        MACEKokkos<Precision>& evaluator,
        std::vector<double> xyz,
        std::vector<double> radii,
        std::vector<double> electric_field);
    // The device-view path: the two coordinate views are held directly, so
    // the staged tiled walk stages nothing on the host.
    FoundationPipelineCursor(
        MACEKokkos<Precision>& evaluator,
        Kokkos::View<const double*> xyz,
        Kokkos::View<const double*> radii,
        std::vector<double> electric_field);

    FoundationPipelineRoute route() const noexcept { return route_; }
    std::string route_name() const;
    const std::vector<std::string>& checkpoints() const { return checkpoints_; }
    const std::vector<int>& stage_ids() const { return stage_ids_; }
    std::string position() const;
    bool finished() const noexcept;
    std::size_t bundle_generation() const noexcept { return table_generation_; }

    FoundationPipelineStep step();
    const FoundationPipelineReport& run_all();
    const FoundationPipelineReport& run_until(const std::string& checkpoint);
    const FoundationPipelineReport& report() const { return report_; }
    FoundationPipelineReducedResult reduce_results(double volume);
    FoundationPipelineSegmentedResult reduce_segmented_results(
        std::span<const std::int64_t> atom_offsets,
        std::span<const double> volumes,
        std::span<const double> field_volumes = {});
    bool completed() const;
    void reset();
    // Replace the input geometry of a reset cursor in place.  A caller that
    // kept the prepared graph across evaluations reuses the cursor instead of
    // rebuilding its two uploads; the extents must match the ones the cursor
    // was built with, and no evaluation may still be in progress.
    void update_geometry(const std::vector<double>& xyz,
        const std::vector<double>& radii);

    pipeline_state::PipelineStateView state_view() const;
    std::map<std::string, pipeline_state::PipelineFieldSignature>
    field_signatures() const;
    void capture_retained_state();
    void poison_dynamic_outputs_for_testing();
    // Test seam: reseat one retained adjoint slab directly after its primal
    // in one fresh allocation, the closest disjoint placement an allocator
    // can produce.  Requires a fresh cursor under full retention.
    std::size_t seat_adjoint_after_primal_for_testing(const std::string& adjoint);
    void require_current_generation() const;

    // -- transactional stage swap (Task 7) ------------------------------
    // The checkpoint name one admitted stage artifact serves (one-to-one on
    // MH0), or an empty list for a stage this route does not admit.
    std::vector<std::string> artifact_coverage(const std::string& stage) const;
    // The subset of `artifact_coverage(stage)` already launched in the current
    // evaluation. A finished cursor reports its whole coverage.
    std::vector<std::string> consumed_transitions(const std::string& stage) const;
    std::uint64_t artifact_generation(const std::string& stage) const;
    // The path of the module this cursor last launched for one artifact
    // (`""` before its first launch). Diagnostic identity for swap tests.
    std::string launched_module_path(const std::string& stage) const;
    // Load, validate, and commit one candidate artifact for future launches.
    // Refuses a stage whose served transition already ran and returns the new
    // per-artifact generation. No model table, bundle generation, workspace
    // buffer, or cursor position is touched.
    std::uint64_t swap_stage(const FoundationPipelineStageSwapRequest& request);
    // The module a stage launch must use: this cursor's replacement when one
    // was committed, otherwise the evaluator's admitted module.
    const symmetrix::execution::OperatorModule& module(int stage) const;
    // Mark one stage's served transition consumed immediately before its
    // native launch, so a failed or partial launch can never be swapped around.
    void mark_stage_consumed(int stage);
    // Record the module actually launched for one stage (called by the evaluator
    // launch hook, immediately before the launch).
    void record_stage_launch(int stage);
    // Blocking device-to-host reads of the compact edge count this cursor has
    // performed. The walk must not read it; a state capture does.
    std::uint64_t active_edge_count_reads() const noexcept
    { return active_edge_count_reads_; }

private:
    template <typename> friend class ::MACEKokkos;

    FoundationPipelineCursor(
        MACEKokkos<Precision>& evaluator,
        Kokkos::View<double*> owned_xyz,
        Kokkos::View<double*> owned_radii,
        Kokkos::View<const double*> electric_field);
    FoundationPipelineCursor(
        MACEKokkos<Precision>& evaluator,
        Kokkos::View<const double*> xyz,
        Kokkos::View<const double*> radii,
        Kokkos::View<const double*> electric_field,
        bool adopt_active_evaluation);
    void complete_evaluation();
    void require_generations() const;
    void begin_evaluation();
    void finish_transition(std::string_view checkpoint);
    bool selected(std::string_view checkpoint) const;
    void record_stage(int stage);
    int route_stage_index(const std::string& stage) const;
    const std::string& stage_checkpoint(int stage) const;
    void mark_consumed(int stage);
    // Read the compact edge count (the terminal sentinel of the receiver
    // offsets) to the host. Blocking: it fences the factorized stream, so only
    // a state capture may call it.
    std::int64_t read_active_compact_edges() const;

    MACEKokkos<Precision>& evaluator_;
    FoundationPipelineRoute route_;
    FoundationPipelineTopology topology_;
    std::vector<std::string> checkpoints_;
    std::vector<int> stage_ids_;
    std::size_t position_ = 0;
    std::size_t stop_position_ = 0;
    FoundationPipelineReport report_;
    int num_nodes_ = 0;
    int num_edges_ = 0;
    std::uint64_t graph_generation_ = 0;
    std::uint64_t table_generation_ = 0;
    std::uint64_t expected_active_epoch_ = 0;
    bool positions_geometry_ = false;
    bool evaluation_started_ = false;
    bool transition_consumed_ = false;
    bool run_sequence_ = false;
    bool external_completion_ = false;
    bool results_reduced_ = false;
    std::array<double, 3> polarization_{};
    mutable std::uint64_t active_edge_count_reads_ = 0;
    Kokkos::View<double*> owned_xyz_;
    Kokkos::View<double*> owned_radii_;
    Kokkos::View<const double*> xyz_;
    Kokkos::View<const double*> radii_;
    Kokkos::View<const double*> electric_field_;

    // Task 7: per-session replacements. A committed candidate lives here and
    // only this cursor's launch hook reads it; the evaluator's admitted array
    // is never mutated. Generations are per artifact and survive `reset()`.
    std::array<std::unique_ptr<symmetrix::execution::OperatorModule>, 9>
        replacement_modules_;
    std::array<std::uint64_t, 9> artifact_generation_{};
    std::array<bool, 9> replaced_{};
    std::vector<std::string> consumed_transitions_;
    std::array<std::string, 9> launched_module_paths_{};
};

const std::vector<std::string>& foundation_pipeline_checkpoints(
    FoundationPipelineRoute route);

} // namespace symmetrix::foundation_pipeline
