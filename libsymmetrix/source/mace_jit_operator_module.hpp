#pragma once

#include "mace_jit_operator_module_abi.h"
#include "mace_jit_r0_contract.hpp"
#include "foundation_pipeline_abi.h"
#include "mh1_pipeline_abi.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace symmetrix::execution {

// Closed foundation stage profile vocabulary. Empty request declarations
// normalize to the generic profile; descriptor/cache/manifest declarations
// are written only for the V3 profile and are absent for generic.
inline constexpr std::string_view foundation_stage_profile_generic =
    "generic_abi3";
inline constexpr std::string_view foundation_stage_profile_v3 =
    "v3_segmented_fp32";

// Normalizes a profile declaration to one of the closed values; empty means
// the generic profile. Throws std::invalid_argument for any other value.
std::string_view normalize_foundation_stage_profile(std::string_view profile);

struct OperatorModuleExpectation {
    std::uint32_t kind = 0;
    std::string_view artifact_id;
    std::string_view structure_fingerprint;
    std::string_view target;
    std::uint32_t scalar_kind = 0;
    std::uint32_t scalar_size = 0;
    std::uint32_t required_capabilities = 0;
    std::int32_t input_components = 0;
    std::int32_t output_components = 0;
    std::int32_t correlation = 0;
    std::int32_t term_count = 0;
    std::int32_t max_threads_per_block = 0;
    std::int32_t expected_threads_per_block = 0;
    std::int32_t schedule_revision = 0;
    std::int32_t persistent_blocks_per_compute_unit = 0;
    std::int32_t r0_channels = 0;
    std::int32_t r0_l_max = 0;
    std::int32_t r0_density_extent_multiplier = 0;
    std::int32_t r0_density_owners_per_block = 0;
    std::int32_t r0_density_threads_per_block = 0;
    std::int32_t r0_density_persistent = 0;
    std::int32_t r0_forward_extent_multiplier = 0;
    std::int32_t r0_forward_owners_per_block = 0;
    std::int32_t r0_forward_threads_per_block = 0;
    std::int32_t r0_forward_persistent = 0;
    std::int32_t r0_reverse_prepare_extent_multiplier = 0;
    std::int32_t r0_reverse_prepare_owners_per_block = 0;
    std::int32_t r0_reverse_prepare_threads_per_block = 0;
    std::int32_t r0_reverse_prepare_persistent = 0;
    std::int32_t r0_coordinate_reverse_extent_multiplier = 0;
    std::int32_t r0_coordinate_reverse_owners_per_block = 0;
    std::int32_t r0_coordinate_reverse_threads_per_block = 0;
    std::int32_t r0_coordinate_reverse_persistent = 0;
    R0LogicalDescriptor r0_descriptor;
    std::int32_t channel_tile = 0;
    std::int32_t forward_node_tile = 0;
    std::int32_t forward_component_tile = 0;
    std::int32_t reverse_node_tile = 0;
    std::int32_t reverse_component_tile = 0;
    std::int32_t logical_tiles_per_block = 0;
    // Host/foundation and MH1 stage identity (kinds 4/5). `stage` and
    // `expected_entry_point` name the single entry the artifact declares;
    // `stage_index` is the foundation launch id; `stage_code` is the packed
    // MH1 (kind, layer, direction) identity; `sequence_version` the MH1
    // sequence literal its descriptor must declare; `profile` the normalized
    // foundation profile (empty means generic). `cache_key` and
    // `cubin_sha256` pin the artifact the cache record must describe.
    std::string_view stage;
    std::string expected_topology;
    std::string expected_access;
    std::string_view expected_entry_point;
    std::string_view cache_key;
    // Source-keyed stage records (M7-A Task 1): the artifact's stage key and
    // the artifact digest. When `stage_key` is set the loader admits a
    // symmetrix-stage-source-manifest/1 entry; legacy request-keyed entries
    // use `cache_key`.
    std::string_view stage_key;
    std::string_view cubin_sha256;
    // True when `path` is an installed package entry (artifact + per-stage
    // manifest, no retained generated source). Requested/user-cache/compiled
    // entries leave this false so the loader recomputes the source identity.
    bool source_free = false;
    std::int32_t stage_index = -1;
    std::int32_t stage_code = -1;
    std::string_view sequence_version;
    std::string_view profile;
};

struct OperatorModuleState;

struct FoundationStageModuleRequest {
    std::string stage;
    std::string path;
    std::string artifact_id;
    std::string stage_fingerprint;
    std::string cache_key;
    std::string cubin_sha256;
    // Canonical stage access declaration and its hash, plus the complete
    // model/fixed-table identity and native bridge identity.
    std::string variant;
    std::string layout;
    std::string target;
    std::string native_source_content_sha256;
    std::string model_sha256;
    // Raw constructor model-file SHA-256 (covers every fixed table byte).
    std::string model_file_sha256;
    std::string access;
    std::string access_sha256;
    // Closed execution profile; empty means "generic_abi3".
    std::string profile;
    // Source-keyed stage entry. The trailing position preserves the existing
    // aggregate-initializer prefix in the Python binding.
    std::string stage_key;
    // True when `path` is an installed package entry: artifact + per-stage
    // manifest, no retained generated source. Requested/user-cache/compiled
    // entries leave this false so the loader recomputes the source identity.
    bool source_free = false;
};

// R0 entry points whose launch grid can be derived from driver-reported
// residency. Density prepare and forward stay on the profile grid.
enum class R0LaunchStage {
    coordinate_reverse,
    prepared_coordinate_reverse,
    reverse_prepare,
};

// The resolved grid and its provenance. `blocks` is always launchable; when
// `selection_source` is "static_fallback" it is the caller's static grid.
struct R0LaunchGridResolution {
    std::int32_t blocks = 0;
    std::int32_t resident_blocks_per_compute_unit = 0;
    std::int32_t resident_wave_blocks = 0;
    std::int32_t waves = 0;
    double wave_utilization = 0.0;
    std::string selection_source = "static_fallback";
    std::string rejection_reason;
};

class OperatorModule {
public:
    static OperatorModule load(
        std::string path, const OperatorModuleExpectation& expectation);

    OperatorModule();
    ~OperatorModule();
    OperatorModule(const OperatorModule&) = delete;
    OperatorModule& operator=(const OperatorModule&) = delete;
    OperatorModule(OperatorModule&&) noexcept;
    OperatorModule& operator=(OperatorModule&&) noexcept;

    explicit operator bool() const noexcept { return state_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    std::string_view artifact_id() const noexcept;
    std::string_view structure_fingerprint() const noexcept;
    std::string_view target() const noexcept;
    std::uint32_t kind() const noexcept;
    std::uint32_t capabilities() const noexcept;
    std::int32_t threads_per_block() const noexcept;
    // Driver-reported resident blocks per SM for an R0 stage's loaded cubin,
    // cached by (function, threads per block, dynamic shared memory). Zero
    // means the driver could not answer; never use it as a divisor.
    std::int32_t r0_resident_blocks_per_compute_unit(
        R0LaunchStage stage, bool retain_harmonic_gradients) const;
    // Resolve an R0 stage's preferred grid from `base_items` (edges or nodes;
    // the plugin applies the stage's extent multiplier and dynamic-smem
    // variant) and the caller's static fallback. A non-zero
    // `calibration_override_blocks_per_sm` wins over the derived value.
    R0LaunchGridResolution resolve_r0_launch_grid(
        R0LaunchStage stage, std::int64_t base_items,
        bool retain_harmonic_gradients, std::int32_t static_blocks,
        std::int32_t compute_units,
        std::int32_t calibration_override_blocks_per_sm = 0) const;
    std::string foundation_stage_descriptor() const;

    // The frozen adaptive-angular dispatch policy of a loaded foundation
    // stage module: the effective group threshold (the launch descriptor's
    // value or the environment override frozen at load), whether the
    // environment supplied it, and the last launch's node count and grid-Y
    // decision. -1 / false / 0 / 0 for a module without the adaptive-angular
    // launch mode; the last-launch pair stays 0 on the host entry, which
    // has no grid.
    std::int32_t foundation_group_threshold() const noexcept;
    bool foundation_group_threshold_from_environment() const noexcept;
    std::int64_t foundation_last_launch_nodes() const noexcept;
    std::int64_t foundation_last_launch_grid_y() const noexcept;
    std::string foundation_r1_schedule_report() const;
    std::string foundation_stage_schedule_report() const;

    // The loaded MH1 stage artifact's declared descriptor (empty for a module
    // of another family). Read by the MH1 bundle loader to record the
    // descriptor the artifact carries into the bundle manifest.
    std::string mh1_stage_descriptor() const;

    // The loaded stage artifact's query-only ``symmetrix_stage_metadata_v1``
    // JSON text, or an empty string when the artifact carries no metadata
    // block. Never used for artifact selection.
    std::string stage_metadata() const;

    // Single entry point of a loaded MH1 stage artifact, resolved at load.
    void* mh1_stage_entry() const noexcept;

    // Packed stage identity (kind, layer, direction) the loaded MH1 stage
    // artifact embedded, or -1 for a module of another family.
    std::int32_t mh1_stage_code() const noexcept;

    // Threads per block of a loaded MH1 radial stage (either direction): one
    // per edge channel, rounded to whole warps; 0 for any other module.
    std::int32_t mh1_radial_threads() const noexcept;

    // Staged launch bindings of the loaded MH1 stage artifact. One overload
    // per stage family: the ABI struct is the stage-scoped launch packet, and
    // the overload's family must agree with the packed stage code the
    // artifact embedded, so a module can never be launched through another
    // stage's binding. A host build calls the artifact's plain C entry with
    // the packet by pointer; a CUDA build launches its `__global__` kernel
    // with the packet by value (the rendered launch geometry, grid-stride
    // over the stage's own owner extent). A HIP build refuses explicitly:
    // there is no MH1 staged device arm.
    void launch_mh1_stage(
        const SymmetrixMh1RadialForwardArgsV1& args,
        void* stream = nullptr) const;
    // The radial reverse declares its block count explicitly: the caller
    // passes the block count the composition recorded (0 selects the
    // declared one-block-per-receiver, grid-limit-capped form).
    void launch_mh1_stage(
        const SymmetrixMh1RadialSourceArgsV1& source_args,
        const SymmetrixMh1RadialEdgeArgsV1& edge_args,
        void* stream = nullptr, std::int32_t radial_blocks = 0) const;
    void launch_mh1_stage(
        const SymmetrixMh1MessageForwardArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1MessageReverseArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1ConditioningForwardArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1ConditioningReverseArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1NodeProgramForwardArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1NodeProgramReverseArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1ReadoutArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_stage(
        const SymmetrixMh1ReadoutArgsV2& args,
        void* stream = nullptr) const;
    std::size_t mh1_reverse_panel_count() const;
    // The layer-1 fold borrows the reverse linear_up GEMM phase wave set with
    // a minimal packet over the same model-resident masked-transposed panels.
    void launch_mh1_fold(
        const SymmetrixMh1NodeProgramReverseArgsV1& args,
        void* stream = nullptr) const;
    std::size_t mh1_fold_phase_count() const;
    // The node-program forward artifact's emitted linear_up interlude. Host
    // keeps its single row-batched wrapper; CUDA launches the resolved
    // zero-init, raw whole-node GEMM waves, and full-width finalize in order.
    void launch_mh1_up_interlude(
        const void* layer_input, const void* linear_parameters,
        const void* h1_bias, const void* node_species, void* up,
        std::int32_t num_nodes, void* stream = nullptr) const;

    // M4.4 5A: the optional factored entry a layer-0 r0/h0 forward artifact
    // exports beside its declared legacy entry (the descriptor entry_points
    // stay the legacy `_unfactored` symbols). Resolved at load as a secondary
    // entry. Ready only when the entry exists AND, on a device build, the
    // factored h0 phase family is complete; any other state keeps the explicit
    // factored route on the named legacy fallback instead of throwing.
    bool mh1_factored_entry_ready() const noexcept;

    // Factored staged launches. The factored r0 packet deliberately carries no
    // neighbor features, message indices, or output mask, and the factored h0
    // packet carries no messages: only the factored arm's own validation
    // permits those nulls, the legacy overloads keep their non-null checks.
    void launch_mh1_factored_stage(
        const SymmetrixMh1RadialForwardArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_factored_stage(
        const SymmetrixMh1NodeProgramForwardArgsV1& args,
        void* stream = nullptr) const;
    // M4.4 5B factored layer-0 reverse launches. The factored h0 reverse
    // consumes the retained forward seam and writes no message adjoint; the
    // factored r0 reverse consumes the projected dPhi0 and writes directed
    // forces only, so its mask/source-adjoint/neighbor-feature arenas are
    // deliberately absent.
    void launch_mh1_factored_stage(
        const SymmetrixMh1NodeProgramReverseArgsV1& args,
        void* stream = nullptr) const;
    void launch_mh1_factored_stage(
        const SymmetrixMh1RadialSourceArgsV1& source_args,
        const SymmetrixMh1RadialEdgeArgsV1& edge_args, void* stream,
        std::int32_t radial_blocks) const;

    // Owned allocation sizes, in scalar elements, for isolated tuning trials.
    // Keep these host-only extents out of the generated kernel ABI.
    struct RadialOutputExtents {
        std::size_t phi1, h1_adj, directed_forces, phi0;
    };
    using R1OutputExtents = RadialOutputExtents;
    void launch_foundation_stage(
        const SymmetrixFoundationPipelineArgsV1& args, void* stream,
        RadialOutputExtents extents = {}) const;
    // The optional descriptor key ``source_row_index``: a module that
    // declares it (the deterministic r1_reverse device variant) takes the
    // evaluator's source-row index as two kernel arguments after the
    // packet. Each launch method refuses the other's module by name; the
    // driver picks the method from the module's own declaration.
    void launch_foundation_stage_with_source_row_index(
        const SymmetrixFoundationPipelineArgsV1& args, void* stream,
        const int* source_row_offsets, const int* source_row_edges) const;
    bool foundation_stage_needs_source_row_index() const noexcept;

    void validate_m0_launch(
        const SymmetrixJitM0ArgsV1& args, bool reverse,
        std::int32_t persistent_blocks) const;
    void validate_m1_launch(
        const SymmetrixJitM1ArgsV1& args, bool reverse,
        std::int32_t persistent_blocks) const;

    void launch_m0_forward(
        const SymmetrixJitM0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m0_reverse(
        const SymmetrixJitM0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m0_forward_strided(
        const SymmetrixJitM0ArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m0_reverse_strided(
        const SymmetrixJitM0ArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m1_forward(
        const SymmetrixJitM1ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m1_reverse(
        const SymmetrixJitM1ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m1_forward_strided(
        const SymmetrixJitM1ArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_m1_reverse_strided(
        const SymmetrixJitM1ArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_r0_density_prepare(
        const SymmetrixJitR0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_r0_forward(
        const SymmetrixJitR0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_r0_reverse_prepare(
        const SymmetrixJitR0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_r0_coordinate_reverse(
        const SymmetrixJitR0ArgsV1& args, void* stream,
        std::int32_t persistent_blocks) const;
    // Prepared-CSR V2 entries of an R0 artifact that declares
    // SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2.
    void launch_r0_prepared_forward(
        const SymmetrixJitR0PreparedArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;
    void launch_r0_prepared_coordinate_reverse(
        const SymmetrixJitR0PreparedArgsV2& args, void* stream,
        std::int32_t persistent_blocks) const;

private:
    explicit OperatorModule(
        std::unique_ptr<OperatorModuleState> state, std::string path) noexcept;
    void reset() noexcept;

    std::unique_ptr<OperatorModuleState> state_;
    std::string path_;
};

} // namespace symmetrix::execution
