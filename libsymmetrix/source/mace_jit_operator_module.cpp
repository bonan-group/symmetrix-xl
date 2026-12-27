#include "mace_jit_operator_module.hpp"
#include "residency_launch_grid.hpp"
#include "jit_codegen_core.hpp"
#include "jit_device_plugin_common.hpp"
#include "jit_stage_source_identity.hpp"
// MH1 stage identity: the packed stage code, the closed kind vocabulary, and
// the pipeline identity literal the kind-5 acceptance compares an artifact's
// embedded identity against.
#include "fast_math_guards.hpp"
#include "mh1_pipeline_packet.hpp"
#include "mh1_pipeline_sequence.hpp"
#include "foundation_launch_policy.hpp"
#include "mh1_cublas_phase.hpp"
// The readout launch geometry the renderer emits: the launcher dispatches the
// same constants, so the two sides cannot drift.
#include "jit_stage_render_mh1_readout.hpp"

#include <Kokkos_Core.hpp>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda.h>
#include "jit_cuda_schedule_tuner.hpp"
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#elif defined(__unix__) || defined(__APPLE__)
// Host-target operator modules: foundation stage and MH1 stage shared
// libraries compiled by the JIT host policy are dlopened and launched through
// the same packet ABI and identity contract as the device cubins.
#define SYMMETRIX_HOST_OPERATOR_MODULES 1
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>
#include "nlohmann/json.hpp"

static_assert(sizeof(SymmetrixJitM0ArgsV1) == 80);
static_assert(sizeof(SymmetrixJitM0ArgsV2) == 112);
static_assert(sizeof(SymmetrixJitM1ArgsV1) == sizeof(SymmetrixJitM0ArgsV1));
static_assert(sizeof(SymmetrixJitR0SplineV1) == 40);
static_assert(sizeof(SymmetrixJitR0ArgsV1) == 264);
// Layout pins for the unified packet set: the prepared-CSR packet is the R0
// packet's exact prefix plus the three CSR slots, and the stage kinds stay
// disjoint from the retained M0/M1/R0 families.
static_assert(sizeof(SymmetrixJitR0PreparedArgsV2)
    == sizeof(SymmetrixJitR0ArgsV1) + 3*sizeof(void*));
static_assert(offsetof(SymmetrixJitR0PreparedArgsV2, receiver_type_offsets)
    == sizeof(SymmetrixJitR0ArgsV1));
static_assert(SYMMETRIX_JIT_OPERATOR_KIND_M0_V1 != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
    && SYMMETRIX_JIT_OPERATOR_KIND_R0_V1 != SYMMETRIX_JIT_OPERATOR_KIND_M1_V1
    && SYMMETRIX_JIT_OPERATOR_KIND_M1_V1
        != SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1
    && SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1
        != SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1);
// ABI 6 keeps the ABI-5 layout: `scalar_size` fills the ABI-5 alignment hole,
// so the packet size and every scalar slot offset stay put whichever scalar
// width a stage source spells. The pin is instantiated once per precision so
// a slot width change cannot move the layout of only one spelling.
template <typename Scalar>
struct FoundationPacketScalarPin {
    static constexpr std::size_t scalar_bytes = sizeof(Scalar);
    static constexpr std::size_t struct_bytes =
        sizeof(SymmetrixFoundationPipelineArgsV1);
    static constexpr std::size_t geometry_offset =
        offsetof(SymmetrixFoundationPipelineArgsV1, geometry);
    static constexpr std::size_t first_arena_offset =
        offsetof(SymmetrixFoundationPipelineArgsV1, phi0);
    static constexpr std::size_t window_row_begin_offset =
        offsetof(SymmetrixFoundationPipelineArgsV1, row_begin);
    static constexpr std::size_t slab_row_begin_offset =
        offsetof(SymmetrixFoundationPipelineArgsV1, slab_row_begin);
};
static_assert(FoundationPacketScalarPin<float>::scalar_bytes == 4);
static_assert(FoundationPacketScalarPin<double>::scalar_bytes == 8);
static_assert(FoundationPacketScalarPin<float>::struct_bytes == 600);
static_assert(FoundationPacketScalarPin<double>::struct_bytes == 600);
static_assert(FoundationPacketScalarPin<float>::geometry_offset == 128);
static_assert(FoundationPacketScalarPin<double>::geometry_offset == 128);
static_assert(FoundationPacketScalarPin<float>::first_arena_offset == 376);
static_assert(FoundationPacketScalarPin<double>::first_arena_offset == 376);
static_assert(FoundationPacketScalarPin<float>::window_row_begin_offset == 544);
static_assert(FoundationPacketScalarPin<double>::window_row_begin_offset == 544);
static_assert(FoundationPacketScalarPin<float>::slab_row_begin_offset == 576);
static_assert(FoundationPacketScalarPin<double>::slab_row_begin_offset == 576);
static_assert(offsetof(SymmetrixFoundationPipelineArgsV1, scalar_size) == 44);
static_assert(SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1 == 8u);
static_assert(SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1 == 2u);
static_assert(SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1 == 2u);

namespace symmetrix::execution {

std::string_view normalize_foundation_stage_profile(std::string_view profile)
{
    if (profile.empty() || profile == foundation_stage_profile_generic)
        return foundation_stage_profile_generic;
    if (profile == foundation_stage_profile_v3)
        return foundation_stage_profile_v3;
    throw std::invalid_argument(
        "Foundation stage profile '"+std::string(profile)
        +"' is not one of the closed supported profiles.");
}

struct OperatorModuleState {
    void* module = nullptr;
    void* owner = nullptr;
    void* forward = nullptr;
    void* reverse = nullptr;
    void* density_prepare = nullptr;
    void* reverse_prepare = nullptr;
    void* coordinate_reverse = nullptr;
    void* prepared_forward = nullptr;
    void* prepared_coordinate_reverse = nullptr;
    std::vector<void*> foundation_entry_points;
    std::string foundation_descriptor;
    FoundationR1Schedule r1_schedule;
    FoundationR0Schedule r0_stage_schedule;
#if defined(KOKKOS_ENABLE_CUDA)
    std::unique_ptr<CudaScheduleTuner> radial_tuner;
#endif
    std::atomic<std::uint64_t> r0_launches{0};
    unsigned radial_entry_count() const {
        return r0_stage_schedule.autotune
            ? r0_stage_schedule.entry_count() : r1_schedule.entry_count();
    }
    std::atomic<unsigned> radial_last_entry{0};
    std::atomic<bool> r1_last_warp{false};
    std::atomic<std::uint64_t> r1_block_launches{0};
    std::atomic<std::uint64_t> r1_warp_launches{0};
    std::atomic<std::int64_t> radial_last_rows{-1};
    std::atomic<std::int64_t> radial_last_edges{0};
    std::atomic<unsigned> radial_last_grid_z{0};
    // MH1 stage artifacts (kind 5): the declared descriptor text and the one
    // resolved entry point, plus the node-program up interlude when the
    // artifact exports it.
    std::string mh1_descriptor;
    // Query-only ``symmetrix_stage_metadata_v1`` text when present.
    std::string metadata;
    void* mh1_entry = nullptr;
    // Task 3: the host-only tiled twin entry of a node-program forward
    // artifact (absent on device artifacts). A tiled packet refuses by name
    // when it is missing.
    void* mh1_tile_entry = nullptr;
    // Task 4: the same secondary entry for a node-program reverse artifact.
    void* mh1_reverse_tile_entry = nullptr;
    // Task 5/6e: the h1 reverse artifact's tiled fold entry. The fold shares
    // the h1 reverse artifact; a tiled fold launch refuses by name when this
    // entry is missing. On a host module it is the plain C `_fold_tile` entry
    // (the transpose and the per-tile join); on a device module it is the
    // `_fold_tile` join kernel, launched after the reverse tile family's
    // `linear_up` GEMM phases over the fold's resident row pair.
    void* mh1_fold_tile_entry = nullptr;
    // Task 6/7d: the receiver-sliced twin of a radial reverse artifact. On a
    // host module it is the plain C `_tile` entry; on a device module it is
    // the `_tile` kernel. A tiled radial reverse packet refuses by name when
    // it is missing.
    void* mh1_radial_tile_entry = nullptr;
    void* mh1_up_interlude_entry = nullptr;
    std::vector<void*> mh1_up_interlude_entries;
    std::vector<std::int32_t> mh1_up_interlude_kind;
    std::int32_t mh1_up_interlude_count = 0;
    // M4.4 5A: the optional factored entry of the layer-0 r0/h0 forward
    // artifacts and, for a device artifact, its complete factored phase
    // family. Absent for every other stage and for a legacy-only artifact.
    void* mh1_factored_entry = nullptr;
    std::vector<void*> mh1_factored_phase_entries;
    std::vector<std::int32_t> mh1_factored_phase_kind;
    std::vector<std::int32_t> mh1_factored_phase_threads;
    std::int32_t mh1_factored_phase_count = 0;
    std::vector<void*> mh1_phase_entries;
    std::vector<std::int32_t> mh1_phase_kind;
    std::vector<std::int32_t> mh1_phase_threads;
    std::vector<std::int32_t> mh1_fold_phase_indices;
    std::int32_t mh1_phase_count = 0;
    // Task 3d/4d: the artifact's tile phase family, resolved when the
    // artifact exports its `<entry>_tile` twin. The first `mh1_phase_count`
    // phases mirror the untiled family (same suffixes, kinds and cuBLAS
    // descriptors/binds — a tile is a launch-side row pair, not a new
    // descriptor); the reverse appends tiled-only node phases (its full-N
    // boundary gather), so the tile count may exceed the untiled count. A
    // tiled launch dispatches here and refuses by name when the family is
    // absent.
    std::vector<void*> mh1_tile_phase_entries;
    std::vector<void*> mh1_tile_epilogue_entries;
    std::vector<std::int32_t> mh1_tile_phase_kind;
    std::vector<std::int32_t> mh1_tile_phase_threads;
    std::int32_t mh1_tile_phase_count = 0;
    // Kind 2/3 phases (FP32 sm_120 cuBLAS GEMMs), indexed like the phase
    // entries: the host descriptor mirror, the launch-struct operand offsets
    // and, for kind 3, the bias epilogue kernel. The executor's handle lives
    // in this module's owner context; the mutex serializes whole launches of
    // a module that has any cuBLAS phase.
    struct Mh1CublasPhase {
        std::string name;
        std::vector<Mh1CublasDescriptor> descriptors;
        std::array<std::int32_t, 3> bind {};
        void* epilogue = nullptr;
    };
    std::vector<Mh1CublasPhase> mh1_cublas_phases;
    // The factored layer-0 forward phase family's cuBLAS mirrors (kind 2/3),
    // indexed like `mh1_factored_phase_entries`.
    std::vector<Mh1CublasPhase> mh1_factored_cublas_phases;
    bool mh1_has_factored_cublas_phase = false;
    // The up interlude has raw-pointer launches rather than a node-program
    // args struct, so its kind-2 descriptors have a separate host mirror.
    std::vector<Mh1CublasPhase> mh1_up_interlude_cublas_phases;
    bool mh1_has_cublas_phase = false;
    std::unique_ptr<Mh1CublasPhaseExecutor> mh1_cublas;
    std::mutex mh1_cublas_mutex;
    // R0 driver occupancy answers, keyed by the complete launch identity.
    // Mutable because the launch bindings are const; guarded because launches
    // may run from more than one stream.
    mutable std::mutex residency_mutex;
    mutable std::vector<symmetrix::execution::ResidencyCacheEntry>
        residency_cache;
    std::int32_t mh1_reverse_panel_count = 0;
    std::int32_t mh1_stage_code = -1;
    std::int32_t mh1_radial_edge_channels = 0;
    std::int32_t foundation_declared_basis_width = 0;
    std::int32_t foundation_channels = 0;
    // Rows per node of the slab this stage hands to its adjoint: the
    // declared input_components of an M reverse stage (edge harmonics for
    // a0 in M0 reverse, hidden harmonics for a1 in M1 reverse).  Stages
    // without channel topology keep zero, which the alias check rejects
    // nothing on.
    std::int32_t foundation_input_components = 0;
    bool foundation_adjoint_input_is_a1 = false;
    std::int32_t foundation_stage = -1;
    bool foundation_single_layer = false;
    // The optional descriptor key ``source_row_index``: the module's
    // foundation kernel takes the evaluator's two index arrays as kernel
    // arguments after the packet.
    bool foundation_source_row_index = false;
    nlohmann::json foundation_access = nlohmann::json::object();
    std::int32_t foundation_rows_per_block = 0;
    std::int32_t foundation_group_threshold = 0;
    // 0 = the launch descriptor's value; 1 = the environment override frozen
    // at module load. The last-launch pair records the dispatch decision the
    // pipeline report surfaces (0 before any launch; the host entry has no
    // grid, so it stays 0 there).
    std::int32_t foundation_group_threshold_source = 0;
    std::atomic<std::int64_t> foundation_last_launch_nodes{0};
    std::atomic<std::int64_t> foundation_last_launch_grid_y{0};
    std::int32_t foundation_groups = 0;
    std::int32_t foundation_shared_bytes = 0;
    std::int32_t foundation_max_receiver_split = 1;
    std::int32_t foundation_multiprocessors = 1;
    enum class FoundationGridY { one, active_types, adaptive_angular };
    enum class FoundationAlias { disjoint, exact_or_disjoint };
    FoundationGridY foundation_grid_y = FoundationGridY::one;
    FoundationAlias foundation_alias = FoundationAlias::disjoint;
    std::string artifact_id;
    std::string structure_fingerprint;
    std::string target;
    std::string r0_schedule;
    std::uint32_t kind = 0;
    std::uint32_t scalar_size = 0;
    std::uint32_t capabilities = 0;
    std::int32_t threads_per_block = 0;
    std::int32_t schedule_revision = 0;
    std::int32_t persistent_blocks_per_compute_unit = 0;
    std::int32_t channel_tile = 0;
    std::int32_t forward_node_tile = 0;
    std::int32_t forward_component_tile = 0;
    std::int32_t reverse_node_tile = 0;
    std::int32_t reverse_component_tile = 0;
    std::int32_t logical_tiles_per_block = 0;
    std::int32_t input_components = 0;
    std::int32_t output_components = 0;
    std::int32_t r0_channels = 0;
    std::int32_t r0_l_max = 0;
    std::int32_t r0_harmonic_count = 0;
    std::int32_t r0_edge_weight_mode = 0;
    std::uint32_t r0_compatibility_version = 0;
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
};

namespace {

constexpr std::size_t mh1_reverse_phase_name_width = 64;
constexpr std::uint32_t mh1_node_program_threads = static_cast<std::uint32_t>(
    mh1_pipeline::mh1_pipeline_node_program_threads);

std::runtime_error module_error(
    const std::string& path, const std::string& message)
{
    return detail::PluginLoaderContext("operator module", path).error(message);
}

void validate_expectation(const OperatorModuleExpectation& expectation)
{
    const bool foundation_stage = expectation.kind
        == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
    const bool mh1_stage =
        expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1;
    if (expectation.kind != SYMMETRIX_JIT_OPERATOR_KIND_M0_V1
        && expectation.kind != SYMMETRIX_JIT_OPERATOR_KIND_M1_V1
        && expectation.kind != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        && !foundation_stage && !mh1_stage)
        throw std::invalid_argument("Execution operator module kind is invalid.");
    if (expectation.artifact_id.empty()
        || expectation.structure_fingerprint.empty()
        || expectation.target.empty())
        throw std::invalid_argument(
            "Execution operator module requires artifact, structure, and target identity.");
    if (expectation.scalar_size != sizeof(float)
        && expectation.scalar_size != sizeof(double))
        throw std::invalid_argument(
            "Execution operator module scalar width is invalid.");
    if (foundation_stage || mh1_stage) {
        // Stage artifacts carry a single declared entry and a cache record,
        // not the M0/M1/R0 tile geometry. Their identity is proven by the
        // cache manifest and the embedded descriptor; both must be declared
        // here so neither can be skipped.
        if (expectation.stage.empty() || expectation.expected_entry_point.empty()
            || (expectation.cache_key.empty() && expectation.stage_key.empty())
            || expectation.cubin_sha256.empty()
            || expectation.max_threads_per_block <= 0)
            throw std::invalid_argument(
                "Execution stage module expectation has invalid identity.");
        if (mh1_stage && (expectation.stage_code < 0
                || expectation.sequence_version.empty()))
            throw std::invalid_argument(
                "Execution MH1 stage module expectation has invalid identity.");
        if (foundation_stage && (expectation.stage_index < 0
                || expectation.expected_topology.empty()))
            throw std::invalid_argument(
                "Execution foundation stage module expectation has invalid identity.");
        return;
    }
    if (expectation.required_capabilities == 0
        || expectation.input_components <= 0
        || expectation.output_components <= 0
        || expectation.correlation <= 0
        || expectation.term_count <= 0
        || expectation.max_threads_per_block <= 0
        || expectation.expected_threads_per_block <= 0
        || expectation.expected_threads_per_block
            > expectation.max_threads_per_block)
        throw std::invalid_argument(
            "Execution operator module expectation has invalid extents.");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        && (expectation.schedule_revision <= 0
            || expectation.persistent_blocks_per_compute_unit <= 0
            || expectation.persistent_blocks_per_compute_unit > 32
            || expectation.r0_channels <= 0 || expectation.r0_l_max < 0
            || expectation.r0_density_extent_multiplier <= 0
            || expectation.r0_density_owners_per_block <= 0
            || expectation.r0_density_threads_per_block <= 0
            || expectation.r0_density_threads_per_block > expectation.max_threads_per_block
            || expectation.r0_density_persistent < 0
            || expectation.r0_density_persistent > 1
            || expectation.r0_forward_extent_multiplier <= 0
            || expectation.r0_forward_owners_per_block <= 0
            || expectation.r0_forward_threads_per_block <= 0
            || expectation.r0_forward_threads_per_block > expectation.max_threads_per_block
            || expectation.r0_forward_persistent < 0
            || expectation.r0_forward_persistent > 1
            || expectation.r0_reverse_prepare_extent_multiplier <= 0
            || expectation.r0_reverse_prepare_owners_per_block <= 0
            || expectation.r0_reverse_prepare_threads_per_block <= 0
            || expectation.r0_reverse_prepare_threads_per_block > expectation.max_threads_per_block
            || expectation.r0_reverse_prepare_persistent < 0
            || expectation.r0_reverse_prepare_persistent > 1
            || expectation.r0_coordinate_reverse_extent_multiplier <= 0
            || expectation.r0_coordinate_reverse_owners_per_block <= 0
            || expectation.r0_coordinate_reverse_threads_per_block <= 0
            || expectation.r0_coordinate_reverse_threads_per_block > expectation.max_threads_per_block
            || expectation.r0_coordinate_reverse_persistent < 0
            || expectation.r0_coordinate_reverse_persistent > 1
            || expectation.r0_descriptor.artifact_id.empty()
            || expectation.r0_descriptor.structure_fingerprint.empty()
            || expectation.r0_descriptor.target.empty()
            || expectation.r0_descriptor.schedule.empty()
            || expectation.r0_descriptor.harmonic_count <= 0
            || expectation.r0_descriptor.compatibility_version == 0))
        throw std::invalid_argument(
            "Execution R0 module expectation has invalid schedule geometry.");
    if (expectation.kind != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        && (expectation.schedule_revision <= 0 || expectation.channel_tile <= 0
            || expectation.forward_node_tile <= 0
            || expectation.forward_component_tile <= 0
            || expectation.reverse_node_tile <= 0
            || expectation.reverse_component_tile <= 0
            || expectation.logical_tiles_per_block <= 0))
        throw std::invalid_argument(
            "Execution symmetric module expectation has invalid launch geometry.");
}

#if defined(KOKKOS_ENABLE_CUDA)

void check_backend(CUresult status, const std::string& operation)
{
    if (status == CUDA_SUCCESS)
        return;
    const char* name = nullptr;
    const char* message = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &message);
    throw std::runtime_error(
        operation+" failed: "+(name == nullptr ? "CUDA_ERROR_UNKNOWN" : name)
        +(message == nullptr ? std::string() : " ("+std::string(message)+")"));
}

template<class Value>
Value read_value(const std::string& path, CUmodule module, const char* symbol)
{
    CUdeviceptr address = 0;
    std::size_t size = 0;
    const auto status = cuModuleGetGlobal(&address, &size, module, symbol);
    if (status != CUDA_SUCCESS)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size != sizeof(Value))
        throw module_error(path, std::string("invalid identity width for ")+symbol);
    Value value {};
    check_backend(cuMemcpyDtoH(&value, address, size), "cuMemcpyDtoH(identity)");
    return value;
}

template<class Value>
std::vector<Value> read_values(const std::string& path, CUmodule module,
    const char* symbol, const std::size_t count)
{
    CUdeviceptr address = 0;
    std::size_t size = 0;
    const auto status = cuModuleGetGlobal(&address, &size, module, symbol);
    if (status != CUDA_SUCCESS)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size != count * sizeof(Value))
        throw module_error(path, std::string("invalid identity extent for ")+symbol);
    std::vector<Value> values(count);
    check_backend(cuMemcpyDtoH(values.data(), address, size),
        "cuMemcpyDtoH(identity array)");
    return values;
}

std::string read_text(const std::string& path, CUmodule module, const char* symbol)
{
    CUdeviceptr address = 0;
    std::size_t size = 0;
    const auto status = cuModuleGetGlobal(&address, &size, module, symbol);
    if (status != CUDA_SUCCESS)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size < 2 || size > 4096)
        throw module_error(path, std::string("invalid identity text for ")+symbol);
    std::string value(size, '\0');
    check_backend(
        cuMemcpyDtoH(value.data(), address, size), "cuMemcpyDtoH(identity text)");
    if (value.back() != '\0')
        throw module_error(path, std::string("unterminated identity text for ")+symbol);
    value.pop_back();
    return value;
}

std::string read_text_optional(
    const std::string& path, CUmodule module, const char* symbol)
{
    CUdeviceptr address = 0;
    std::size_t size = 0;
    const auto status = cuModuleGetGlobal(&address, &size, module, symbol);
    if (status == CUDA_ERROR_NOT_FOUND)
        return {};
    check_backend(status, "cuModuleGetGlobal(metadata)");
    if (size < 2 || size > 65536)
        throw module_error(path, std::string("invalid metadata text for ")+symbol);
    std::string value(size, '\0');
    check_backend(
        cuMemcpyDtoH(value.data(), address, size), "cuMemcpyDtoH(metadata text)");
    if (value.back() != '\0')
        throw module_error(path, std::string("unterminated metadata text for ")+symbol);
    value.pop_back();
    return value;
}

void validate_owner(const OperatorModuleState& state)
{
    CUcontext current = nullptr;
    check_backend(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
    if (current == nullptr || reinterpret_cast<void*>(current) != state.owner)
        throw std::runtime_error(
            "The active CUDA context does not own the Execution operator module");
}

#elif defined(KOKKOS_ENABLE_HIP)

void check_backend(hipError_t status, const std::string& operation)
{
    if (status != hipSuccess)
        throw std::runtime_error(
            operation+" failed: "+hipGetErrorName(status)+" ("
            +hipGetErrorString(status)+")");
}

template<class Value>
Value read_value(const std::string& path, hipModule_t module, const char* symbol)
{
    hipDeviceptr_t address {};
    std::size_t size = 0;
    const auto status = hipModuleGetGlobal(&address, &size, module, symbol);
    if (status != hipSuccess)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size != sizeof(Value))
        throw module_error(path, std::string("invalid identity width for ")+symbol);
    Value value {};
    check_backend(hipMemcpyDtoH(&value, address, size), "hipMemcpyDtoH(identity)");
    return value;
}

template<class Value>
std::vector<Value> read_values(const std::string& path, hipModule_t module,
    const char* symbol, const std::size_t count)
{
    hipDeviceptr_t address {};
    std::size_t size = 0;
    const auto status = hipModuleGetGlobal(&address, &size, module, symbol);
    if (status != hipSuccess)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size != count * sizeof(Value))
        throw module_error(path, std::string("invalid identity extent for ")+symbol);
    std::vector<Value> values(count);
    check_backend(hipMemcpyDtoH(values.data(), address, size),
        "hipMemcpyDtoH(identity array)");
    return values;
}

std::string read_text(
    const std::string& path, hipModule_t module, const char* symbol)
{
    hipDeviceptr_t address {};
    std::size_t size = 0;
    const auto status = hipModuleGetGlobal(&address, &size, module, symbol);
    if (status != hipSuccess)
        throw module_error(path, std::string("missing identity symbol ")+symbol);
    if (size < 2 || size > 4096)
        throw module_error(path, std::string("invalid identity text for ")+symbol);
    std::string value(size, '\0');
    check_backend(
        hipMemcpyDtoH(value.data(), address, size), "hipMemcpyDtoH(identity text)");
    if (value.back() != '\0')
        throw module_error(path, std::string("unterminated identity text for ")+symbol);
    value.pop_back();
    return value;
}

std::string read_text_optional(
    const std::string& path, hipModule_t module, const char* symbol)
{
    hipDeviceptr_t address {};
    std::size_t size = 0;
    const auto status = hipModuleGetGlobal(&address, &size, module, symbol);
    if (status == hipErrorNotFound) {
        (void)hipGetLastError();
        return {};
    }
    check_backend(status, "hipModuleGetGlobal(metadata)");
    if (size < 2 || size > 65536)
        throw module_error(path, std::string("invalid metadata text for ")+symbol);
    std::string value(size, '\0');
    check_backend(
        hipMemcpyDtoH(value.data(), address, size), "hipMemcpyDtoH(metadata text)");
    if (value.back() != '\0')
        throw module_error(path, std::string("unterminated metadata text for ")+symbol);
    value.pop_back();
    return value;
}

void validate_owner(const OperatorModuleState& state)
{
    int current = -1;
    check_backend(hipGetDevice(&current), "hipGetDevice");
    if (reinterpret_cast<void*>(static_cast<std::intptr_t>(current)) != state.owner)
        throw std::runtime_error(
            "The active HIP device does not own the Execution operator module");
}

#elif defined(SYMMETRIX_HOST_OPERATOR_MODULES)

void* host_symbol(
    const std::string& path, void* handle, const char* symbol)
{
    dlerror();
    void* address = dlsym(handle, symbol);
    const char* error = dlerror();
    if (error != nullptr || address == nullptr)
        throw module_error(
            path, std::string("missing identity symbol ")+symbol);
    return address;
}

// M4.4 5A: a secondary entry an artifact may or may not export (the factored
// layer-0 r0/h0 forward). Absence is not an admission error; the explicit
// factored route then selects the named legacy fallback.
void* host_symbol_optional(void* handle, const char* symbol)
{
    dlerror();
    void* address = dlsym(handle, symbol);
    const char* error = dlerror();
    if (error != nullptr)
        return nullptr;
    return address;
}

template<class Value>
Value read_value(const std::string& path, void* handle, const char* symbol)
{
    return *reinterpret_cast<const Value*>(
        host_symbol(path, handle, symbol));
}

std::string read_text(const std::string& path, void* handle, const char* symbol)
{
    const char* const text = reinterpret_cast<const char*>(
        host_symbol(path, handle, symbol));
    const std::size_t size = strnlen(text, 4096);
    if (size == 0 || size >= 4096)
        throw module_error(path, std::string("invalid identity text for ")+symbol);
    return std::string(text, size);
}

std::string read_text_optional(
    const std::string& path, void* handle, const char* symbol)
{
    dlerror();
    void* address = dlsym(handle, symbol);
    const char* error = dlerror();
    if (error != nullptr || address == nullptr)
        return {};
    const char* const text = reinterpret_cast<const char*>(address);
    const std::size_t size = strnlen(text, 65536);
    if (size == 0 || size >= 65536)
        throw module_error(path, std::string("invalid metadata text for ")+symbol);
    return std::string(text, size);
}

void validate_owner(const OperatorModuleState&) {}

#else

void validate_owner(const OperatorModuleState&)
{
    throw std::runtime_error(
        "Execution operator modules require a CUDA-, HIP-, or host-enabled build.");
}

#endif

void validate_identity(
    const std::string& path,
    OperatorModuleState& state,
    const OperatorModuleExpectation& expectation,
    const std::uint32_t abi_version,
    const std::uint32_t scalar_kind,
    const std::uint32_t scalar_size,
    const std::int32_t input_components,
    const std::int32_t output_components,
    const std::int32_t correlation,
    const std::int32_t term_count)
{
    const std::uint32_t expected_abi_version =
        expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
            ? SYMMETRIX_JIT_OPERATOR_R0_ABI_VERSION_V4
            : SYMMETRIX_JIT_OPERATOR_ABI_VERSION_V1;
    if (abi_version != expected_abi_version
        || state.kind != expectation.kind
        || scalar_kind != expectation.scalar_kind
        || scalar_size != expectation.scalar_size
        || input_components != expectation.input_components
        || output_components != expectation.output_components
        || correlation != expectation.correlation
        || term_count != expectation.term_count)
        throw module_error(path, "operator ABI or topology identity does not match");
    if (state.artifact_id != expectation.artifact_id
        || state.structure_fingerprint != expectation.structure_fingerprint
        || state.target != expectation.target)
        throw module_error(path, "artifact, structure, or target identity does not match");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1) {
        if ((state.capabilities&expectation.required_capabilities)
                != expectation.required_capabilities)
            throw module_error(path, "required semantic capabilities are missing");
    } else if (state.capabilities != expectation.required_capabilities) {
        throw module_error(path, "symmetric semantic capabilities do not match");
    }
    if (state.threads_per_block != expectation.expected_threads_per_block
        || state.threads_per_block > expectation.max_threads_per_block)
        throw module_error(path, "thread-block size is invalid for this device");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        && (state.schedule_revision != expectation.schedule_revision
            || state.persistent_blocks_per_compute_unit
                != expectation.persistent_blocks_per_compute_unit
            || state.r0_channels != expectation.r0_channels
            || state.r0_l_max != expectation.r0_l_max
            || state.r0_density_extent_multiplier
                != expectation.r0_density_extent_multiplier
            || state.r0_density_owners_per_block
                != expectation.r0_density_owners_per_block
            || state.r0_density_threads_per_block
                != expectation.r0_density_threads_per_block
            || state.r0_density_persistent
                != expectation.r0_density_persistent
            || state.r0_forward_extent_multiplier
                != expectation.r0_forward_extent_multiplier
            || state.r0_forward_owners_per_block
                != expectation.r0_forward_owners_per_block
            || state.r0_forward_threads_per_block
                != expectation.r0_forward_threads_per_block
            || state.r0_forward_persistent
                != expectation.r0_forward_persistent
            || state.r0_reverse_prepare_extent_multiplier
                != expectation.r0_reverse_prepare_extent_multiplier
            || state.r0_reverse_prepare_owners_per_block
                != expectation.r0_reverse_prepare_owners_per_block
            || state.r0_reverse_prepare_threads_per_block
                != expectation.r0_reverse_prepare_threads_per_block
            || state.r0_reverse_prepare_persistent
                != expectation.r0_reverse_prepare_persistent
            || state.r0_coordinate_reverse_extent_multiplier
                != expectation.r0_coordinate_reverse_extent_multiplier
            || state.r0_coordinate_reverse_owners_per_block
                != expectation.r0_coordinate_reverse_owners_per_block
            || state.r0_coordinate_reverse_threads_per_block
                != expectation.r0_coordinate_reverse_threads_per_block
            || state.r0_coordinate_reverse_persistent
                != expectation.r0_coordinate_reverse_persistent))
        throw module_error(path, "R0 schedule profile or launch geometry does not match");
    if (expectation.kind != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        && (state.schedule_revision != expectation.schedule_revision
            || state.channel_tile != expectation.channel_tile
            || state.forward_node_tile != expectation.forward_node_tile
            || state.forward_component_tile != expectation.forward_component_tile
            || state.reverse_node_tile != expectation.reverse_node_tile
            || state.reverse_component_tile != expectation.reverse_component_tile
            || state.logical_tiles_per_block != expectation.logical_tiles_per_block))
        throw module_error(path, "symmetric schedule or launch geometry does not match");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1) {
        std::uint32_t logical_capabilities = 0;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_DENSITY_PREPARE_V1)
            logical_capabilities |= r0_density_prepare_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_FORWARD_V1)
            logical_capabilities |= r0_forward_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_REVERSE_PREPARE_V1)
            logical_capabilities |= r0_reverse_prepare_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_COORDINATE_REVERSE_V1)
            logical_capabilities |= r0_coordinate_reverse_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_COMPACT_GEOMETRY_V1)
            logical_capabilities |= r0_compact_geometry_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_PRECOMPUTED_SCALE_V1)
            logical_capabilities |= r0_precomputed_scale_capability;
        if (state.capabilities&SYMMETRIX_JIT_OPERATOR_R0_RECEIVER_BATCH_V1)
            logical_capabilities |= r0_receiver_batch_capability;
        const R0LogicalDescriptor actual{
            state.artifact_id, state.structure_fingerprint, state.target,
            state.r0_schedule, scalar_kind, scalar_size, logical_capabilities,
            state.r0_channels, state.r0_l_max, state.r0_harmonic_count,
            state.r0_edge_weight_mode, state.schedule_revision,
            state.r0_compatibility_version};
        if (const auto field = r0_descriptor_mismatch(
                actual, expectation.r0_descriptor); !field.empty())
            throw module_error(
                path, "logical R0 descriptor field "+std::string(field)
                    +" does not match");
    }
}

void validate_kind_identity(
    const std::string& path,
    const OperatorModuleState& state,
    const OperatorModuleExpectation& expectation)
{
    if (state.kind != expectation.kind)
        throw module_error(path, "operator kind identity does not match");
}

std::string sha256_hex(const std::vector<char>& bytes)
{
    // Shared JIT digest: bare 64-character lowercase hex, the spelling every
    // cache key, manifest digest, and artifact name uses.
    return symmetrix::codegen::sha256_hex(
        std::string(bytes.data(), bytes.size()));
}

// A symmetrix-stage-source-manifest/1 record names the semantic stage key
// instead of a request key. The loader checks the identity envelope here; the
// local cache admission path has already recomputed the key from the stored
// source and verified the artifact digest before publishing.
void validate_source_stage_cache(
    const std::string& path, const nlohmann::json& manifest,
    const std::vector<char>& bytes,
    const OperatorModuleExpectation& expectation)
{
    const std::string expected_stage_key = expectation.stage_key.empty()
        ? std::string(expectation.cache_key)
        : std::string(expectation.stage_key);
    if (expected_stage_key.empty())
        throw module_error(
            path, "source-keyed stage entry requires a stage key expectation");
    symmetrix::stageidentity::InstalledEntry installed;
    try {
        if (expectation.source_free) {
            // Installed package entry: artifact + per-stage manifest only.
            // The recorded source identity is trusted release provenance;
            // location, manifest structure, and artifact bytes are verified
            // here, and the artifact digest is compared again below.
            installed = symmetrix::stageidentity::validate_installed_entry(
                std::filesystem::path(path).parent_path(), expected_stage_key,
                std::string(expectation.target));
        } else {
            // The local entry recomputes the source identity from the retained
            // source and verifies the artifact on disk. Do it before loading so
            // a retained-source-only tamper is rejected even when the manifest
            // and artifact bytes agree with each other.
            symmetrix::stageidentity::validate_local_entry(
                std::filesystem::path(path).parent_path(), expected_stage_key,
                std::string(expectation.target));
        }
        symmetrix::stageidentity::validate_source_manifest(manifest);
    } catch (const std::exception& error) {
        throw module_error(path, error.what());
    }
    if (expectation.source_free && !expectation.expected_access.empty()) {
        // The stage key hashes only the emitted body, so an access-only
        // change keeps the same key. The installed manifest must record the
        // access contract digest at package build time; an entry that records
        // none is refused rather than silently trusted.
        const auto& recorded = installed.manifest.find("access_sha256");
        if (recorded == installed.manifest.end()) {
            throw module_error(
                path, "installed stage manifest records no access contract");
        }
        const std::string expected =
            symmetrix::codegen::sha256_hex(
                std::string(expectation.expected_access));
        if (!recorded->is_string()
            || recorded->get_ref<const std::string&>() != expected)
            throw module_error(
                path,
                "installed stage access contract does not match the resolved "
                "stage");
    }
    const auto& identity = manifest.at("source_identity");
    if (identity.at("stage_key").get<std::string>()
        != expected_stage_key)
        throw module_error(
            path, "source stage key does not match the requested stage");
    const auto& artifact = manifest.at("artifact");
    const std::string actual_sha256 = sha256_hex(bytes);
    if (artifact.at("name").get<std::string>()
            != std::filesystem::path(path).filename().string()
        || artifact.at("sha256").get<std::string>() != actual_sha256
        || actual_sha256 != expectation.cubin_sha256
        || artifact.at("size").get<std::uint64_t>() != bytes.size())
        throw module_error(
            path, "source stage artifact identity does not match");
    const auto& provenance = manifest.at("provenance");
    if (provenance.contains("stage")) {
        if (!provenance.at("stage").is_string()
            || provenance.at("stage").get<std::string>() != expectation.stage)
            throw module_error(
                path, "source stage provenance stage does not match");
    }
}

void validate_foundation_stage_cache(
    const std::string& path, const std::vector<char>& bytes,
    const OperatorModuleExpectation& expectation)
{
    const auto artifact_path = std::filesystem::path(path);
    try {
        std::ifstream input(artifact_path.parent_path()/"manifest.json");
        if (!input)
            throw module_error(path, "foundation stage cache manifest is missing");
        const auto manifest = nlohmann::json::parse(input);
        if (manifest.contains("format")
            && manifest.at("format").is_string()
            && manifest.at("format").get<std::string>()
                == symmetrix::stageidentity::source_manifest_format) {
            validate_source_stage_cache(path, manifest, bytes, expectation);
            return;
        }
        const auto actual_sha256 = sha256_hex(bytes);
        const auto& stage_request = manifest.at("key_inputs").at("build")
            .at("request").at("request");
        // Target publications carry the twelve cache-identity fields and no
        // provenance block; the build request itself names the variant. A
        // record that does carry provenance must agree with it.
        std::string declared_variant = stage_request.at("variant")
            .get<std::string>();
        if (manifest.contains("provenance")
            && manifest.at("provenance").is_object()) {
            const auto& provenance = manifest.at("provenance");
            if (provenance.at("stage").get<std::string>() != expectation.stage
                || provenance.at("variant").get<std::string>()
                    != declared_variant)
                throw module_error(
                    path, "foundation stage provenance does not match");
        }
        const auto expected_artifact =
            std::string(expectation.stage)+":"+declared_variant;
        if (manifest.at("cache_key").get<std::string>() != expectation.cache_key
            || manifest.at("artifact").get<std::string>()
                != artifact_path.filename().string()
            || manifest.at("artifact_sha256").get<std::string>() != actual_sha256
            || actual_sha256 != expectation.cubin_sha256
            || expectation.artifact_id != expected_artifact)
            throw module_error(
                path, "foundation stage cache or cubin identity does not match");
        auto cache_topology = stage_request.at("topology");
        auto expected_topology = nlohmann::json::parse(expectation.expected_topology);
        if (cache_topology.contains("edge_tile")) {
            const auto edge_tile = cache_topology.at("edge_tile").get<std::int32_t>();
            if ((edge_tile != 64 && edge_tile != 128)
                || stage_request.at("launch").at("edge_tile").get<std::int32_t>()
                    != edge_tile)
                throw module_error(path, "foundation stage cache edge tile does not match");
            cache_topology.erase("edge_tile");
            expected_topology.erase("edge_tile");
        }
        if (cache_topology != expected_topology)
            throw module_error(path, "foundation stage cache topology does not match");
        // Legacy manifests omit the generic profile; canonical bundle
        // manifests record either supported profile explicitly.
        std::string_view expected_profile;
        try {
            expected_profile =
                normalize_foundation_stage_profile(expectation.profile);
        } catch (const std::invalid_argument& error) {
            throw module_error(path, error.what());
        }
        if (stage_request.contains("profile")) {
            if (stage_request.at("profile").get<std::string>()
                    != std::string(expected_profile))
                throw module_error(
                    path, "foundation stage cache profile does not match");
        } else if (expected_profile != foundation_stage_profile_generic) {
            throw module_error(path, "foundation stage cache profile does not match");
        }
    } catch (const nlohmann::json::exception& error) {
        throw module_error(path, std::string("invalid stage cache manifest: ")+error.what());
    }
}

// First difference between two declared topology objects, named with the
// parameter and both values; empty when they agree.
std::string topology_difference(const nlohmann::json& actual,
    const nlohmann::json& expected, const std::string& prefix)
{
    if (actual == expected)
        return std::string();
    const auto label = [&prefix](const std::string& key) {
        return prefix.empty() ? key : prefix+"."+key;
    };
    if (actual.is_object() && expected.is_object()) {
        for (auto it = actual.begin(); it != actual.end(); ++it) {
            const auto other = expected.find(it.key());
            if (other == expected.end())
                return label(it.key())+": "+it.value().dump()+" is absent "
                    "from the declared topology";
            auto difference = topology_difference(
                it.value(), *other, label(it.key()));
            if (!difference.empty())
                return difference;
        }
        for (auto it = expected.begin(); it != expected.end(); ++it)
            if (!actual.contains(it.key()))
                return label(it.key())+": absent from the artifact, declared "
                    +it.value().dump();
        return std::string();
    }
    return prefix+": "+actual.dump()+" != "+expected.dump();
}

// MH1 stage artifact cache (kind 5): the record an MH1 stage build publishes
// in the artifact's own manifest.json. Both the device (NVRTC) and host
// records carry the build request with the stage identity, the stage's
// declared topology, and the sequence literal.
void validate_mh1_stage_cache(
    const std::string& path, const std::vector<char>& bytes,
    const OperatorModuleExpectation& expectation)
{
    const auto artifact_path = std::filesystem::path(path);
    const std::string label = "MH1 stage cache";
    try {
        std::ifstream input(artifact_path.parent_path()/"manifest.json");
        if (!input)
            throw module_error(path, label+" manifest is missing");
        const auto manifest = nlohmann::json::parse(input);
        if (manifest.contains("format")
            && manifest.at("format").is_string()
            && manifest.at("format").get<std::string>()
                == symmetrix::stageidentity::source_manifest_format) {
            validate_source_stage_cache(path, manifest, bytes, expectation);
            return;
        }
        const auto actual_sha256 = sha256_hex(bytes);
        const auto& build = manifest.at("key_inputs").at("build");
        const auto& stage_build =
            build.contains("request") && build.at("request").is_object()
                && build.at("request").contains("request")
            ? build.at("request") : build;
        const auto& request = stage_build.at("request");
        const auto cache_key = manifest.at("cache_key").get<std::string>();
        if (cache_key != expectation.cache_key)
            throw module_error(path, label+" cache_key: '"+cache_key
                +"' != '"+std::string(expectation.cache_key)+"'");
        const auto artifact_name = manifest.at("artifact").get<std::string>();
        if (artifact_name != artifact_path.filename().string())
            throw module_error(path, label+" artifact: '"+artifact_name
                +"' != '"+artifact_path.filename().string()+"'");
        const auto declared_sha256 =
            manifest.at("artifact_sha256").get<std::string>();
        if (declared_sha256 != actual_sha256)
            throw module_error(path, label+" artifact_sha256: '"
                +declared_sha256+"' != '"+actual_sha256+"'");
        if (actual_sha256 != expectation.cubin_sha256)
            throw module_error(path, "artifact_sha256: '"+actual_sha256
                +"' != '"+std::string(expectation.cubin_sha256)+"'");
        const auto stage = request.at("stage").get<std::string>();
        if (stage != expectation.stage)
            throw module_error(path, label+" stage: '"+stage+"' != '"
                +std::string(expectation.stage)+"'");
        const auto variant = request.at("variant").get<std::string>();
        const auto artifact_id = stage+":"+variant;
        if (artifact_id != expectation.artifact_id)
            throw module_error(path, label+" artifact_id: '"+artifact_id
                +"' != '"+std::string(expectation.artifact_id)+"'");
        const auto sequence = stage_build.at("sequence").get<std::string>();
        if (sequence != expectation.sequence_version)
            throw module_error(path, label+" sequence: '"+sequence+"' != '"
                +std::string(expectation.sequence_version)+"'");
        if (!expectation.expected_topology.empty()) {
            const auto expected_topology =
                nlohmann::json::parse(expectation.expected_topology);
            const auto difference = topology_difference(
                request.at("topology"), expected_topology, "topology");
            if (!difference.empty())
                throw module_error(path, label+": "+difference);
        }
    } catch (const nlohmann::json::exception& error) {
        throw module_error(
            path, label+" manifest is malformed: "+std::string(error.what()));
    }
}

// Host artifact manifests come from the generic JIT host cache: the build
// request sits directly under ``key_inputs.build.request`` and provenance is
// absent, so the stage/variant identity is proven by the module's exported
// descriptor instead of the manifest.
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
void validate_foundation_stage_host_cache(
    const std::string& path, const std::vector<char>& bytes,
    const OperatorModuleExpectation& expectation)
{
    const auto artifact_path = std::filesystem::path(path);
    try {
        std::ifstream input(artifact_path.parent_path()/"manifest.json");
        if (!input)
            throw module_error(path, "foundation stage cache manifest is missing");
        const auto manifest = nlohmann::json::parse(input);
        if (manifest.contains("format")
            && manifest.at("format").is_string()
            && manifest.at("format").get<std::string>()
                == symmetrix::stageidentity::source_manifest_format) {
            validate_source_stage_cache(path, manifest, bytes, expectation);
            return;
        }
        const auto actual_sha256 = sha256_hex(bytes);
        const auto& stage_request = manifest.at("key_inputs").at("build")
            .at("request");
        if (manifest.at("cache_key").get<std::string>() != expectation.cache_key
            || manifest.at("artifact").get<std::string>()
                != artifact_path.filename().string()
            || manifest.at("artifact_sha256").get<std::string>() != actual_sha256
            || actual_sha256 != expectation.cubin_sha256)
            throw module_error(
                path, "foundation stage host cache identity does not match");
        auto cache_topology = stage_request.at("topology");
        auto expected_topology = nlohmann::json::parse(expectation.expected_topology);
        if (cache_topology.contains("edge_tile")) {
            const auto edge_tile = cache_topology.at("edge_tile").get<std::int32_t>();
            if ((edge_tile != 64 && edge_tile != 128)
                || stage_request.at("launch").at("edge_tile").get<std::int32_t>()
                    != edge_tile)
                throw module_error(path, "foundation stage cache edge tile does not match");
            cache_topology.erase("edge_tile");
            expected_topology.erase("edge_tile");
        }
        if (cache_topology != expected_topology)
            throw module_error(path, "foundation stage cache topology does not match");
        std::string_view expected_profile;
        try {
            expected_profile =
                normalize_foundation_stage_profile(expectation.profile);
        } catch (const std::invalid_argument& error) {
            throw module_error(path, error.what());
        }
        if (stage_request.contains("profile")) {
            if (stage_request.at("profile").get<std::string>()
                    != std::string(expected_profile))
                throw module_error(
                    path, "foundation stage host cache profile does not match");
        } else if (expected_profile != foundation_stage_profile_generic) {
            throw module_error(path, "foundation stage host cache profile does not match");
        }
    } catch (const nlohmann::json::exception& error) {
        throw module_error(path, std::string("invalid stage cache manifest: ")+error.what());
    }
}
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) \
    || defined(SYMMETRIX_HOST_OPERATOR_MODULES)
nlohmann::json validate_foundation_stage_descriptor(
    const std::string& path, OperatorModuleState& state,
    const OperatorModuleExpectation& expectation,
    const std::string& descriptor_text, const std::string& topology_text)
{
    nlohmann::json descriptor;
    try {
        descriptor = nlohmann::json::parse(descriptor_text);
        auto topology = nlohmann::json::parse(topology_text);
        if (descriptor.at("version").get<std::uint32_t>()
            != SYMMETRIX_FOUNDATION_STAGE_DESCRIPTOR_V1)
            throw module_error(path, "unsupported foundation stage descriptor version");
        if (descriptor.at("stage").get<std::string>() != expectation.stage
            || descriptor.at("launch_id").get<std::int32_t>()
                != expectation.stage_index)
            throw module_error(path, "foundation stage identity does not match");
        const auto variant = descriptor.at("variant").get<std::string>();
        if (state.artifact_id != expectation.artifact_id
            || state.artifact_id != std::string(expectation.stage)+":"+variant
            || state.structure_fingerprint != expectation.structure_fingerprint
            || state.target != expectation.target)
            throw module_error(path, "foundation stage artifact identity does not match");
        if (descriptor.at("abi").get<std::string>()
                != "symmetrix.foundation-pipeline/8"
            || descriptor.at("layout").get<std::string>() != "angular-slabs-v1")
            throw module_error(path, "foundation stage ABI or layout does not match");
        std::string_view requested_profile;
        try {
            requested_profile =
                normalize_foundation_stage_profile(expectation.profile);
        } catch (const std::invalid_argument& error) {
            throw module_error(path, error.what());
        }
        if (descriptor.contains("profile")) {
            if (descriptor.at("profile").get<std::string>()
                    != std::string(foundation_stage_profile_v3)
                || requested_profile != foundation_stage_profile_v3)
                throw module_error(
                    path, "foundation stage descriptor profile does not match");
        } else if (requested_profile != foundation_stage_profile_generic) {
            throw module_error(
                path, "foundation stage descriptor profile does not match");
        }

        const auto& launch = descriptor.at("launch");
        state.foundation_stage = expectation.stage_index;
        state.foundation_single_layer = expectation.sequence_version
            == "angular-slabs-single-layer-v1";
        if (state.foundation_single_layer) {
            if (expectation.expected_access.empty())
                throw module_error(
                    path, "single-layer foundation stage access is missing");
            state.foundation_access =
                nlohmann::json::parse(expectation.expected_access);
        }
        state.threads_per_block = launch.at("threads").get<std::int32_t>();
        state.foundation_rows_per_block =
            launch.at("rows_per_block").get<std::int32_t>();
        state.foundation_group_threshold =
            launch.at("group_threshold").get<std::int32_t>();
        state.foundation_groups = launch.at("groups").get<std::int32_t>();
        state.foundation_shared_bytes =
            launch.at("shared_bytes").get<std::int32_t>();
        state.foundation_max_receiver_split =
            launch.at("max_receiver_split").get<std::int32_t>();
        if (state.foundation_max_receiver_split < 1
            || state.foundation_max_receiver_split > 4)
            throw module_error(path, "invalid foundation max receiver split");
        const auto grid_y = launch.at("grid_y_mode").get<std::string>();
        if (grid_y == "one")
            state.foundation_grid_y = OperatorModuleState::FoundationGridY::one;
        else if (grid_y == "active_types")
            state.foundation_grid_y =
                OperatorModuleState::FoundationGridY::active_types;
        else if (grid_y == "adaptive_angular")
            state.foundation_grid_y =
                OperatorModuleState::FoundationGridY::adaptive_angular;
        else
            throw module_error(path, "unsupported foundation stage grid-Y mode");
        const auto alias = launch.at("alias_class").get<std::string>();
        if (alias == "disjoint")
            state.foundation_alias = OperatorModuleState::FoundationAlias::disjoint;
        else if (alias == "exact_or_disjoint")
            state.foundation_alias =
                OperatorModuleState::FoundationAlias::exact_or_disjoint;
        else
            throw module_error(path, "unsupported foundation stage alias class");
        const auto edge_tile = launch.at("edge_tile").get<std::int32_t>();
        if (state.threads_per_block <= 0 || state.foundation_rows_per_block <= 0
            || state.foundation_group_threshold < 0
            || state.foundation_groups <= 0
            || state.foundation_shared_bytes < 0
            || (edge_tile != 64 && edge_tile != 128))
            throw module_error(path, "invalid foundation stage launch extents");
        // The adaptive-angular threshold is scheduling policy: after the
        // descriptor extents are validated, the environment override may
        // freeze any nonnegative node count (0 forces the single-group
        // shape, a huge value the split shape). Values beyond INT32_MAX
        // saturate: the comparison is against an int32 node count, and the
        // split arm stays selected either way.
        if (state.foundation_grid_y
            == OperatorModuleState::FoundationGridY::adaptive_angular) {
            if (const auto override =
                    symmetrix::execution::
                        foundation_angular_group_threshold_override(
                            expectation.stage)) {
                state.foundation_group_threshold =
                    *override > static_cast<long long>(INT32_MAX)
                    ? INT32_MAX
                    : static_cast<std::int32_t>(*override);
                state.foundation_group_threshold_source = 1;
            }
        }
        if (topology.contains("edge_tile")) {
            if (topology.at("edge_tile").get<std::int32_t>() != edge_tile)
                throw module_error(path, "foundation stage edge-tile topology mismatch");
            topology.erase("edge_tile");
        }
        auto expected_topology =
            nlohmann::json::parse(expectation.expected_topology);
        expected_topology.erase("edge_tile");
        if (topology != expected_topology)
            throw module_error(path, "foundation stage topology does not match");
        if (topology.value("kind", std::string()) == "m_node_channel") {
            state.foundation_channels = topology.at("channels").get<std::int32_t>();
            state.foundation_input_components =
                topology.at("input_components").get<std::int32_t>();
        }
        state.foundation_adjoint_input_is_a1 = expectation.stage == "m1_reverse";

        const bool forward = expectation.stage == "r1_forward";
        const bool cuda_r1 = (forward || expectation.stage == "r1_reverse")
            && expectation.target.starts_with("sm_")
            && expectation.scalar_kind == 1 && expectation.scalar_size == 4;
        if (cuda_r1)
            state.r1_schedule = FoundationR1Schedule::derive(
                forward, variant, expectation.target, edge_tile);
        if (FoundationR1Schedule::row_variant(variant)
            && (!cuda_r1 || state.foundation_single_layer
                || topology.value("kind", "") != "r1_receiver_channel"
                || state.threads_per_block != topology.at("channels").get<int>()
                || state.foundation_rows_per_block != 1 || grid_y != "adaptive_angular"
                || state.foundation_groups != 4 || state.foundation_shared_bytes != 0
                || state.foundation_max_receiver_split != (forward ? 1 : 4)
                || edge_tile != (forward ? 64 : 128)
                || alias != (forward ? "disjoint" : "exact_or_disjoint")
                || descriptor.value("source_row_index", false)))
            throw module_error(path, "invalid foundation R1 row schedule geometry");

        const bool r0_forward = expectation.stage == "r0_forward";
        const bool r0 = r0_forward || expectation.stage == "r0_reverse";
        state.r0_stage_schedule = FoundationR0Schedule::derive(variant);
        if (state.r0_stage_schedule.autotune
            && (!r0 || !expectation.target.starts_with("sm_")
                || expectation.scalar_kind != 1 || expectation.scalar_size != 4
                || state.foundation_single_layer
                || topology.value("kind", "") != "r0_row_species_basis"
                || state.threads_per_block != (r0_forward ? 64 : 128)
                || state.foundation_rows_per_block != (r0_forward ? 2 : 1)
                || grid_y != "active_types" || state.foundation_groups != 1
                || state.foundation_shared_bytes != 0
                || state.foundation_max_receiver_split != 1 || edge_tile != 64
                || alias != "disjoint"
                || descriptor.value("source_row_index", false)))
            throw module_error(path, "invalid foundation R0 autotune geometry");

        const auto& entry_points = descriptor.at("entry_points");
        const auto& schedule = state.r1_schedule;
        const auto entry_count = state.radial_entry_count();
        if (!entry_points.is_array() || entry_points.size() != entry_count)
            throw module_error(path, "foundation stage entry point declaration does not match");
        for (unsigned i = 0; i < entry_count; ++i) {
            const auto name = state.r0_stage_schedule.autotune
                ? state.r0_stage_schedule.entry(expectation.expected_entry_point, i)
                : schedule.entry(expectation.expected_entry_point, i);
            if (entry_points[i] != name)
                throw module_error(path, "foundation stage entry point declaration does not match");
        }
        if (schedule.multiple_entries && !schedule.autotune)
            state.r1_schedule.warp_min_rows = foundation_row_threshold_override(
                expectation.stage, forward ? "SYMMETRIX_R1_FORWARD_WARP_MIN_ROWS"
                                           : "SYMMETRIX_R1_REVERSE_WARP_MIN_ROWS");
        // The optional source-row index declaration: absent means the
        // kernel takes the packet alone, as every existing module does.
        state.foundation_source_row_index =
            descriptor.value("source_row_index", false);
        state.foundation_descriptor = descriptor.dump();
        if (auto found = topology.find("basis_width");
            found != topology.end() && found->is_number_integer())
            state.foundation_declared_basis_width =
                found->get<std::int32_t>();
        return descriptor;
    } catch (const nlohmann::json::exception& error) {
        throw module_error(path, std::string("invalid foundation stage metadata: ")+error.what());
    }
}

std::size_t mh1_expected_depth(const OperatorModuleExpectation& expectation)
{
    const auto layers = nlohmann::json::parse(expectation.expected_topology)
        .at("layers").get<std::size_t>();
    if (mh1_pipeline::mh1_pipeline_sequence_version_for(layers)
        != expectation.sequence_version)
        throw std::invalid_argument("MH1 module sequence does not match its depth.");
    return layers;
}

std::uint32_t mh1_expected_abi(const OperatorModuleExpectation& expectation)
{
    return mh1_expected_depth(expectation) == SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1
        ? SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V1 : SYMMETRIX_MH1_PIPELINE_ABI_VERSION_V2;
}

// MH1 stage identity (kind 5): the symbols an MH1 stage artifact exports,
// compared against the expectation. The stage code is the packed (kind,
// layer, direction) identity, so one comparison pins the stage family, the
// interaction layer, and the direction.
void validate_mh1_stage_identity(const std::string& path,
    OperatorModuleState& state, const OperatorModuleExpectation& expectation,
    const std::uint32_t abi_version, const std::uint32_t scalar_kind,
    const std::uint32_t scalar_size, const std::uint32_t stage_code)
{
    const auto named = [&path](const std::string& parameter,
                           const std::string& actual,
                           const std::string& expected) {
        return module_error(path, parameter+": "+actual+" != "+expected);
    };
    if (state.kind != expectation.kind)
        throw named("kind", std::to_string(state.kind),
            std::to_string(expectation.kind));
    if (abi_version != mh1_expected_abi(expectation))
        throw named("abi_version", std::to_string(abi_version),
            std::to_string(mh1_expected_abi(expectation)));
    if (scalar_kind != expectation.scalar_kind)
        throw named("scalar_kind", std::to_string(scalar_kind),
            std::to_string(expectation.scalar_kind));
    if (scalar_size != expectation.scalar_size)
        throw named("scalar_size", std::to_string(scalar_size),
            std::to_string(expectation.scalar_size));
    if (stage_code != static_cast<std::uint32_t>(expectation.stage_code))
        throw named("stage_code", std::to_string(stage_code),
            std::to_string(expectation.stage_code));
    if (state.artifact_id != expectation.artifact_id)
        throw named("artifact_id", "'"+state.artifact_id+"'",
            "'"+std::string(expectation.artifact_id)+"'");
    if (state.structure_fingerprint != expectation.structure_fingerprint)
        throw named("structure_fingerprint", "'"+state.structure_fingerprint+"'",
            "'"+std::string(expectation.structure_fingerprint)+"'");
    if (state.target != expectation.target)
        throw named("target", "'"+state.target+"'",
            "'"+std::string(expectation.target)+"'");
    state.mh1_stage_code = static_cast<std::int32_t>(stage_code);
}

// MH1 stage descriptor (kind 5): the declared identity, ABI, layout, the one
// entry point, and the emitted topology. The descriptor's own kind/layer/
// direction must recompute its stage code, and that code, the stage name, the
// sequence literal, the artifact id, the target, and the topology must agree
// with the expectation.
nlohmann::json validate_mh1_stage_descriptor(const std::string& path,
    OperatorModuleState& state, const OperatorModuleExpectation& expectation,
    const std::string& descriptor_text, const std::string& topology_text)
{
    nlohmann::json descriptor;
    const auto named = [&path](const std::string& parameter,
                           const std::string& actual,
                           const std::string& expected) {
        return module_error(path, parameter+": "+actual+" != "+expected);
    };
    try {
        descriptor = nlohmann::json::parse(descriptor_text);
        const auto version = descriptor.at("version").get<std::uint32_t>();
        if (version != SYMMETRIX_MH1_STAGE_DESCRIPTOR_V1)
            throw named("descriptor version", std::to_string(version),
                std::to_string(SYMMETRIX_MH1_STAGE_DESCRIPTOR_V1));
        const auto stage = descriptor.at("stage").get<std::string>();
        if (stage != expectation.stage)
            throw named("stage", "'"+stage+"'",
                "'"+std::string(expectation.stage)+"'");
        const auto sequence = descriptor.at("sequence").get<std::string>();
        if (sequence != expectation.sequence_version)
            throw named("sequence", "'"+sequence+"'",
                "'"+std::string(expectation.sequence_version)+"'");
        const auto abi = descriptor.at("abi").get<std::string>();
        if (abi != mh1_pipeline::mh1_pipeline_identity_for(mh1_expected_depth(expectation)))
            throw named("abi", "'"+abi+"'",
                "'"+std::string(mh1_pipeline::mh1_pipeline_identity_for(mh1_expected_depth(expectation)))+"'");
        const auto abi_version = descriptor.at("abi_version").get<std::uint32_t>();
        if (abi_version != mh1_expected_abi(expectation))
            throw named("abi_version", std::to_string(abi_version),
                std::to_string(mh1_expected_abi(expectation)));
        const auto layout = descriptor.at("layout").get<std::string>();
        if (layout != "angular-slabs-v1")
            throw named("layout", "'"+layout+"'", "'angular-slabs-v1'");
        const auto kind_name = descriptor.at("kind").get<std::string>();
        mh1_pipeline::Mh1StageKind kind{};
        if (!mh1_pipeline::mh1_stage_kind_from_name(kind_name, kind))
            throw named("kind", "'"+kind_name+"'",
                "'radial|conditioning|message|node_program|readout'");
        const auto layer = descriptor.at("layer").get<std::int32_t>();
        if (layer < 0
            || static_cast<std::uint32_t>(layer)
                >= SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2)
            throw named("layer", std::to_string(layer),
                "a layer in [0, "
                    +std::to_string(SYMMETRIX_MH1_PIPELINE_LAYER_CAPACITY_V2)
                    +")");
        const auto direction = descriptor.at("direction").get<std::string>();
        if (direction != "forward" && direction != "reverse")
            throw named("direction", "'"+direction+"'",
                "'forward|reverse'");
        const bool reverse = direction == "reverse";
        const auto recomputed = mh1_pipeline::mh1_stage_code(
            kind, static_cast<std::size_t>(layer), reverse);
        const auto declared_code = descriptor.at("stage_code").get<std::int64_t>();
        if (declared_code != static_cast<std::int64_t>(recomputed))
            throw named("stage_code",
                std::to_string(declared_code)+" (descriptor kind/layer/"
                "direction recompute)",
                std::to_string(recomputed));
        if (declared_code != expectation.stage_code)
            throw named("stage_code", std::to_string(declared_code),
                std::to_string(expectation.stage_code));
        const auto variant = descriptor.at("variant").get<std::string>();
        if (state.artifact_id != stage+":"+variant)
            throw named("artifact_id", "'"+state.artifact_id+"'",
                "'"+stage+":"+variant+"'");
        if (state.artifact_id != expectation.artifact_id)
            throw named("artifact_id", "'"+state.artifact_id+"'",
                "'"+std::string(expectation.artifact_id)+"'");
        const auto target = descriptor.at("target").get<std::string>();
        if (target != expectation.target)
            throw named("target", "'"+target+"'",
                "'"+std::string(expectation.target)+"'");
        if (state.structure_fingerprint != expectation.structure_fingerprint)
            throw named("structure_fingerprint", "'"
                    +state.structure_fingerprint+"'",
                "'"+std::string(expectation.structure_fingerprint)+"'");
        const auto& entry_points = descriptor.at("entry_points");
        if (!entry_points.is_array() || entry_points.size() != 1
            || !entry_points.front().is_string())
            throw module_error(path, "entry_points: a single entry point is "
                "required, the descriptor declares "
                +std::to_string(entry_points.is_array()
                        ? entry_points.size() : 0));
        const auto entry_point = entry_points.front().get<std::string>();
        if (entry_point != expectation.expected_entry_point)
            throw named("entry_point", "'"+entry_point+"'",
                "'"+std::string(expectation.expected_entry_point)+"'");
        const auto topology = nlohmann::json::parse(topology_text);
        const auto expected_topology =
            nlohmann::json::parse(expectation.expected_topology);
        const auto difference =
            topology_difference(topology, expected_topology, "topology");
        if (!difference.empty())
            throw module_error(path, "topology: "+difference);
        if (kind == mh1_pipeline::Mh1StageKind::radial) {
            const auto channels = topology.at("edge_channels").get<std::int32_t>();
            if (channels <= 0 || channels > 1024)
                throw module_error(
                    path, "radial topology edge_channels must be in [1,1024]");
            state.mh1_radial_edge_channels = channels;
        }
        state.mh1_descriptor = descriptor.dump();
        return descriptor;
    } catch (const nlohmann::json::exception& error) {
        throw module_error(path,
            std::string("invalid MH1 stage metadata: ")+error.what());
    }
}
#endif

#if defined(KOKKOS_ENABLE_CUDA)
void load_foundation_stage_metadata(
    const std::string& path, CUmodule module, OperatorModuleState& state,
    const OperatorModuleExpectation& expectation)
{
    const auto descriptor = validate_foundation_stage_descriptor(
        path, state, expectation,
        read_text(path, module, "symmetrix_foundation_stage_descriptor_v1"),
        read_text(path, module, "symmetrix_foundation_stage_topology_v1"));
    const auto& entry_points = descriptor.at("entry_points");
    CUdevice device = 0;
    check_backend(cuCtxGetDevice(&device), "cuCtxGetDevice");
    int device_threads = 0;
    int device_shared = 0;
    check_backend(cuDeviceGetAttribute(&device_threads,
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device),
        "cuDeviceGetAttribute(max threads)");
    check_backend(cuDeviceGetAttribute(&device_shared,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device),
        "cuDeviceGetAttribute(max shared memory)");
    check_backend(cuDeviceGetAttribute(&state.foundation_multiprocessors,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device),
        "cuDeviceGetAttribute(multiprocessor count)");
    for (const auto& entry : entry_points) {
        const auto name = entry.get<std::string>();
        CUfunction function = nullptr;
        check_backend(cuModuleGetFunction(&function, module, name.c_str()),
            "cuModuleGetFunction(foundation stage)");
        int function_threads = 0;
        int static_shared = 0;
        int dynamic_shared = 0;
        check_backend(cuFuncGetAttribute(&function_threads,
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function),
            "cuFuncGetAttribute(max threads)");
        check_backend(cuFuncGetAttribute(&static_shared,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function),
            "cuFuncGetAttribute(static shared memory)");
        check_backend(cuFuncGetAttribute(&dynamic_shared,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function),
            "cuFuncGetAttribute(dynamic shared memory)");
        if (state.threads_per_block > function_threads
            || state.threads_per_block > device_threads
            || state.threads_per_block > expectation.max_threads_per_block
            || state.foundation_shared_bytes > dynamic_shared
            || static_shared+state.foundation_shared_bytes > device_shared)
            throw module_error(path, "foundation stage launch exceeds CUDA limits");
        state.foundation_entry_points.push_back(reinterpret_cast<void*>(function));
    }
    if (state.r1_schedule.autotune || state.r0_stage_schedule.autotune) {
        const bool r0 = state.r0_stage_schedule.autotune;
        int driver = 0;
        check_backend(cuDriverGetVersion(&driver), "cuDriverGetVersion");
        // Graph extents are deliberately absent. The cubin digest also
        // separates live source overrides that preserve stage topology.
        nlohmann::json identity = {
            {"policy", r0 ? "r0-cuda-events-v1" : "r1-cuda-events-v2"},
            {"target", state.target}, {"driver", driver},
            {"stage", state.artifact_id}, {"precision", "float32"},
            {"structure", state.structure_fingerprint},
            {"cubin_sha256", std::string(expectation.cubin_sha256)}};
        // Retain the original R1 cache identity. R0 has fixed launch geometry.
        if (!r0) {
            identity["group_threshold"] = state.foundation_group_threshold;
            identity["group_override"] = state.foundation_group_threshold_source != 0;
        }
        const int candidates = r0 ? state.r0_stage_schedule.entry_count()
            : state.r1_schedule.entry_count() *
                (state.foundation_group_threshold_source ? 1 : 2);
        state.radial_tuner = std::make_unique<CudaScheduleTuner>(
            ScheduleCache(path, identity, expectation.source_free),
            !r0 && state.r1_schedule.default_warp ? 1 : 0,
            candidates, std::string(expectation.stage));
    }
}
#elif defined(KOKKOS_ENABLE_HIP)
void load_foundation_stage_metadata(
    const std::string& path, hipModule_t module, OperatorModuleState& state,
    const OperatorModuleExpectation& expectation)
{
    const auto descriptor = validate_foundation_stage_descriptor(
        path, state, expectation,
        read_text(path, module, "symmetrix_foundation_stage_descriptor_v1"),
        read_text(path, module, "symmetrix_foundation_stage_topology_v1"));
    const auto& entry_points = descriptor.at("entry_points");
    int device = -1;
    check_backend(hipGetDevice(&device), "hipGetDevice");
    int device_threads = 0;
    int device_shared = 0;
    check_backend(hipDeviceGetAttribute(&device_threads,
        hipDeviceAttributeMaxThreadsPerBlock, device),
        "hipDeviceGetAttribute(max threads)");
    auto shared_status = hipDeviceGetAttribute(&device_shared,
        hipDeviceAttributeSharedMemPerBlockOptin, device);
    if (shared_status == hipErrorInvalidValue || shared_status == hipErrorNotSupported)
        shared_status = hipDeviceGetAttribute(&device_shared,
            hipDeviceAttributeMaxSharedMemoryPerBlock, device);
    check_backend(shared_status, "hipDeviceGetAttribute(max shared memory)");
    check_backend(hipDeviceGetAttribute(&state.foundation_multiprocessors,
        hipDeviceAttributeMultiprocessorCount, device),
        "hipDeviceGetAttribute(multiprocessor count)");
    for (const auto& entry : entry_points) {
        const auto name = entry.get<std::string>();
        hipFunction_t function = nullptr;
        check_backend(hipModuleGetFunction(&function, module, name.c_str()),
            "hipModuleGetFunction(foundation stage)");
        int function_threads = 0;
        int static_shared = 0;
        int dynamic_shared = 0;
        check_backend(hipFuncGetAttribute(&function_threads,
            HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function),
            "hipFuncGetAttribute(max threads)");
        check_backend(hipFuncGetAttribute(&static_shared,
            HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function),
            "hipFuncGetAttribute(static shared memory)");
        check_backend(hipFuncGetAttribute(&dynamic_shared,
            HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function),
            "hipFuncGetAttribute(dynamic shared memory)");
        if (state.threads_per_block > function_threads
            || state.threads_per_block > device_threads
            || state.threads_per_block > expectation.max_threads_per_block
            || state.foundation_shared_bytes > dynamic_shared
            || static_shared+state.foundation_shared_bytes > device_shared)
            throw module_error(path, "foundation stage launch exceeds HIP limits");
        state.foundation_entry_points.push_back(reinterpret_cast<void*>(function));
    }
}
#endif

} // namespace

namespace {

// Driver occupancy answer for one launch identity, memoized on the module
// state. The cache is keyed on (function, threads, dynamic shared memory) and
// guarded because launches may run from more than one stream.
std::int32_t resident_blocks_per_sm_query(
    const OperatorModuleState& state, void* function,
    const std::int32_t threads_per_block,
    const std::uint32_t dynamic_shared_bytes)
{
    if (function == nullptr || threads_per_block <= 0)
        return 0;
    const symmetrix::execution::ResidencyQuery query{
        function, threads_per_block, dynamic_shared_bytes};
    {
        const std::lock_guard<std::mutex> lock(state.residency_mutex);
        if (const auto* cached =
                symmetrix::execution::find_residency_cache_entry(
                    state.residency_cache, query))
            return cached->resident_blocks_per_sm;
    }
    std::int32_t resident = 0;
#if defined(KOKKOS_ENABLE_CUDA)
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, reinterpret_cast<CUfunction>(function),
            threads_per_block, dynamic_shared_bytes) != CUDA_SUCCESS)
        resident = 0;
#elif defined(KOKKOS_ENABLE_HIP)
    if (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, reinterpret_cast<hipFunction_t>(function),
            threads_per_block, dynamic_shared_bytes) != hipSuccess) {
        static_cast<void>(hipGetLastError());
        resident = 0;
    }
#else
    (void)dynamic_shared_bytes;
#endif
    if (resident < 0)
        resident = 0;
    {
        const std::lock_guard<std::mutex> lock(state.residency_mutex);
        symmetrix::execution::store_residency_cache_entry(
            state.residency_cache, query, resident);
    }
    return resident;
}

// Launch geometry of one R0 stage, with the dynamic shared memory the kernel
// is launched with. The coordinate-reverse kernel reserves gradient scratch
// only when harmonic gradients are not retained, which changes its
// residency, so that variant is part of the identity.
struct R0LaunchGeometry {
    void* function = nullptr;
    std::int64_t extent_multiplier = 1;
    std::int32_t owners_per_block = 0;
    std::int32_t threads_per_block = 0;
    std::uint32_t dynamic_shared_bytes = 0;
    // A non-persistent stage launches the data-derived grid and ignores any
    // persistent cap, so it must not be offered a derived or calibrated grid.
    bool persistent = true;
};

R0LaunchGeometry r0_launch_geometry(
    const OperatorModuleState& state,
    const symmetrix::execution::R0LaunchStage stage,
    const bool retain_harmonic_gradients)
{
    using symmetrix::execution::R0LaunchStage;
    switch (stage) {
    case R0LaunchStage::coordinate_reverse:
        return {
            state.coordinate_reverse,
            state.r0_coordinate_reverse_extent_multiplier,
            state.r0_coordinate_reverse_owners_per_block,
            state.r0_coordinate_reverse_threads_per_block,
            retain_harmonic_gradients ? 0u
                : static_cast<std::uint32_t>(
                    state.r0_coordinate_reverse_owners_per_block*3
                    *state.r0_harmonic_count*state.scalar_size),
            state.r0_coordinate_reverse_persistent != 0};
    case R0LaunchStage::prepared_coordinate_reverse:
        return {
            state.prepared_coordinate_reverse, 1,
            state.threads_per_block, state.threads_per_block, 0u,
            state.r0_coordinate_reverse_persistent != 0};
    case R0LaunchStage::reverse_prepare:
        return {
            state.reverse_prepare,
            state.r0_reverse_prepare_extent_multiplier,
            state.r0_reverse_prepare_owners_per_block,
            state.r0_reverse_prepare_threads_per_block, 0u,
            state.r0_reverse_prepare_persistent != 0};
    }
    return {};
}

// Warm every R0 residency the launch path can ask for, so the first launch
// does not pay a driver call. Both harmonic-gradient variants are warmed
// because one kernel serves both.
void warm_r0_residency_cache(const OperatorModuleState& state)
{
    for (const bool retain : {false, true}) {
        const auto geometry = r0_launch_geometry(
            state, symmetrix::execution::R0LaunchStage::coordinate_reverse,
            retain);
        static_cast<void>(resident_blocks_per_sm_query(
            state, geometry.function, geometry.threads_per_block,
            geometry.dynamic_shared_bytes));
    }
    for (const auto stage : {
            symmetrix::execution::R0LaunchStage::prepared_coordinate_reverse,
            symmetrix::execution::R0LaunchStage::reverse_prepare}) {
        const auto geometry = r0_launch_geometry(state, stage, true);
        static_cast<void>(resident_blocks_per_sm_query(
            state, geometry.function, geometry.threads_per_block,
            geometry.dynamic_shared_bytes));
    }
}

} // namespace

OperatorModule OperatorModule::load(
    std::string path, const OperatorModuleExpectation& expectation)
{
    if (path.empty())
        throw std::invalid_argument("Execution operator module path is empty.");
    validate_expectation(expectation);
#if defined(KOKKOS_ENABLE_CUDA)
    auto bytes =
        detail::PluginLoaderContext("CUDA", path).read_elf_binary("cubin");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1)
        validate_foundation_stage_cache(path, bytes, expectation);
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1)
        validate_mh1_stage_cache(path, bytes, expectation);
    CUcontext context = nullptr;
    check_backend(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    if (context == nullptr)
        throw module_error(path, "no CUDA context is active");
    CUmodule module = nullptr;
    check_backend(cuModuleLoadData(&module, bytes.data()), "cuModuleLoadData");
    try {
        auto state = std::make_unique<OperatorModuleState>();
        state->module = reinterpret_cast<void*>(module);
        state->owner = reinterpret_cast<void*>(context);
        if (expectation.kind
                == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1) {
            state->kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_kind_v1");
            const auto abi = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1");
            const auto scalar_kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1");
            const auto scalar_size = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1");
            state->artifact_id = read_text(
                path, module, "symmetrix_operator_artifact_id_v1");
            state->structure_fingerprint = read_text(
                path, module, "symmetrix_operator_structure_fingerprint_v1");
            state->target = read_text(
                path, module, "symmetrix_operator_target_v1");
            state->metadata = read_text_optional(
                path, module, "symmetrix_stage_metadata_v1");
            if (!expectation.stage_key.empty() && state->metadata.empty())
                throw module_error(
                    path, "source-keyed stage artifact carries no metadata");
            if (state->kind != expectation.kind
                || abi != SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1
                || scalar_kind != expectation.scalar_kind
                || scalar_size != expectation.scalar_size)
                throw module_error(path, "foundation stage ABI identity does not match");
            // The module's declared width drives the launch packet's
            // span checks; the identity comparison above pinned it to the
            // build request.
            state->scalar_size = scalar_size;
            load_foundation_stage_metadata(path, module, *state, expectation);
            return OperatorModule(std::move(state), std::move(path));
        }
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1) {
            state->kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_kind_v1");
            const auto abi = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1");
            const auto scalar_kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1");
            const auto scalar_size = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1");
            const auto stage_code = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_stage_code_v1");
            state->artifact_id = read_text(
                path, module, "symmetrix_operator_artifact_id_v1");
            state->structure_fingerprint = read_text(
                path, module, "symmetrix_operator_structure_fingerprint_v1");
            state->target = read_text(
                path, module, "symmetrix_operator_target_v1");
            state->metadata = read_text_optional(
                path, module, "symmetrix_stage_metadata_v1");
            if (!expectation.stage_key.empty() && state->metadata.empty())
                throw module_error(
                    path, "source-keyed stage artifact carries no metadata");
            validate_mh1_stage_identity(path, *state, expectation, abi,
                scalar_kind, scalar_size, stage_code);
            validate_mh1_stage_descriptor(path, *state, expectation,
                read_text(path, module, "symmetrix_mh1_stage_descriptor_v1"),
                read_text(path, module, "symmetrix_mh1_stage_topology_v1"));
            // Single-entry proof: the one declared entry point must resolve in
            // this module. A CUDA module's entry is the artifact's
            // `__global__` kernel, launched by value through the device
            // dispatch in the launch bindings; a host module's entry is the
            // plain C wrapper over the same source.
            CUfunction entry = nullptr;
            check_backend(cuModuleGetFunction(&entry, module,
                std::string(expectation.expected_entry_point).c_str()),
                "cuModuleGetFunction(MH1 stage)");
            state->mh1_entry = reinterpret_cast<void*>(entry);
            // Resolve the complete init/GEMM/finalize family before admission.
            // A legacy serial-only artifact is not a device fallback.
            const auto code = static_cast<std::uint32_t>(state->mh1_stage_code);
            const bool node_program =
                mh1_pipeline::mh1_stage_code_kind(code)
                == SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1;
            // M2.1: only layer 1's forward still owns an up interlude; layer
            // 0 gathers its up rows from the reduced per-element table.
            const auto node_program_layer =
                mh1_pipeline::mh1_stage_code_layer(code);
            if (node_program && code%2u == 0u && node_program_layer != 0u) {
                const std::string interlude =
                    "symmetrix_mh1_"+std::string(expectation.stage)
                    +"_up_interlude";
                state->mh1_up_interlude_count = read_value<std::int32_t>(
                    path, module, (interlude+"_count_v1").c_str());
                const std::int32_t count = state->mh1_up_interlude_count;
                if (count < 2)
                    throw module_error(path, "MH1 up interlude is incomplete");
                state->mh1_up_interlude_kind = read_values<std::int32_t>(
                    path, module, (interlude+"_kind_v1").c_str(), count);
                const auto names = read_values<char>(path, module,
                    (interlude+"_names_v1").c_str(),
                    static_cast<std::size_t>(count)*mh1_reverse_phase_name_width);
                const auto descriptor_counts = read_values<std::int32_t>(path,
                    module, (interlude+"_desc_count_v1").c_str(), count);
                state->mh1_up_interlude_entries.resize(count);
                state->mh1_up_interlude_cublas_phases.resize(count);
                for (std::int32_t index = 0; index < count; ++index) {
                    const auto begin = names.begin()
                        +index*mh1_reverse_phase_name_width;
                    const auto end = std::find(begin,
                        begin+mh1_reverse_phase_name_width, '\0');
                    if (end == begin+mh1_reverse_phase_name_width || end == begin)
                        throw module_error(path, "MH1 up interlude name is invalid");
                    const std::string suffix(begin, end);
                    const std::string expected = index == 0 ? "init"
                        : index == count-1 ? "finalize"
                        : index == 1 ? "gemm"
                        : "gemm_wave"+std::to_string(index-1);
                    const std::int32_t kind =
                        state->mh1_up_interlude_kind[index];
                    const bool endpoint = index == 0 || index == count-1;
                    if (suffix != expected
                        || (endpoint ? kind != 0
                            : (kind != 1 && kind != mh1_phase_kind_cublas)))
                        throw module_error(path,
                            "MH1 up interlude phase order is invalid");
                    const std::string name = interlude+"_"+suffix;
                    CUfunction phase = nullptr;
                    check_backend(cuModuleGetFunction(&phase, module, name.c_str()),
                        "cuModuleGetFunction(MH1 up interlude phase)");
                    state->mh1_up_interlude_entries[index] =
                        reinterpret_cast<void*>(phase);
                    if (kind == mh1_phase_kind_cublas) {
                        if (!mh1_cublas_available())
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" needs a cuBLAS build");
                        if (expectation.scalar_size != sizeof(float))
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" requires an FP32 artifact");
                        if (descriptor_counts[index] <= 0)
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" has no descriptor");
                        auto& cublas =
                            state->mh1_up_interlude_cublas_phases[index];
                        cublas.name = name;
                        try {
                            const auto bytes = read_values<std::byte>(path, module,
                                (name+"_desc_v1").c_str(),
                                static_cast<std::size_t>(descriptor_counts[index])
                                    *sizeof(Mh1CublasDescriptor));
                            cublas.descriptors =
                                mh1_cublas_descriptors(bytes, kind, name);
                        } catch (const std::invalid_argument& error) {
                            throw module_error(path, error.what());
                        }
                        state->mh1_has_cublas_phase = true;
                    }
                }
            }
            if (node_program) {
                const bool reverse = code%2u == 1u;
                const std::string direction = reverse ? "reverse" : "forward";
                const std::string stem = std::string(expectation.expected_entry_point);
                state->mh1_phase_count = read_value<std::int32_t>(path, module,
                    (stem+"_phase_count_v1").c_str());
                if (state->mh1_phase_count <= 0)
                    throw module_error(path, "MH1 "+direction+" phase sequence is empty");
                state->mh1_phase_kind = read_values<std::int32_t>(path, module,
                    (stem+"_phase_kind_v1").c_str(), state->mh1_phase_count);
                try {
                    state->mh1_phase_threads = read_values<std::int32_t>(
                        path, module, (stem+"_phase_threads_v1").c_str(),
                        state->mh1_phase_count);
                } catch (const std::exception&) {
                    state->mh1_phase_threads.assign(
                        static_cast<std::size_t>(state->mh1_phase_count),
                        mh1_node_program_threads);
                }
                for (std::int32_t width : state->mh1_phase_threads)
                    if (width <= 0 || width > 1024)
                        throw module_error(path,
                            "MH1 "+direction+" phase thread width is invalid");
                if (reverse) {
                    state->mh1_reverse_panel_count = read_value<std::int32_t>(
                        path, module, (stem+"_panel_count_v1").c_str());
                    if (state->mh1_reverse_panel_count <= 0)
                        throw module_error(path, "MH1 reverse panel arena is empty");
                }
                const auto phase_names = read_values<char>(path, module,
                    (stem+"_phase_names_v1").c_str(),
                    static_cast<std::size_t>(state->mh1_phase_count)
                        *mh1_reverse_phase_name_width);
                const auto descriptor_counts = read_values<std::int32_t>(path,
                    module, (stem+"_phase_desc_count_v1").c_str(),
                    state->mh1_phase_count);
                state->mh1_phase_entries.resize(state->mh1_phase_count);
                state->mh1_cublas_phases.resize(state->mh1_phase_count);
                for (std::int32_t index = 0; index < state->mh1_phase_count; ++index) {
                    const std::int32_t kind = state->mh1_phase_kind[index];
                    if (kind < 0 || kind > mh1_phase_kind_cublas_epilogue)
                        throw module_error(path, "MH1 "+direction+" phase kind is invalid");
                    const auto begin = phase_names.begin()
                        +index*mh1_reverse_phase_name_width;
                    const auto end = std::find(begin,
                        begin+mh1_reverse_phase_name_width, '\0');
                    if (end == begin+mh1_reverse_phase_name_width || end == begin)
                        throw module_error(path, "MH1 "+direction+" phase name is invalid");
                    const std::string suffix(begin, end);
                    const std::string name = stem+"_phase"+std::to_string(index)
                        +"_"+suffix;
                    // Every phase resolves its kernel: for kind 2/3 it is the
                    // in-artifact SIMT reference the production walk skips.
                    CUfunction phase = nullptr;
                    check_backend(cuModuleGetFunction(&phase, module, name.c_str()),
                        "cuModuleGetFunction(MH1 "+direction+" phase)");
                    state->mh1_phase_entries[index] = reinterpret_cast<void*>(phase);
                    if (kind >= mh1_phase_kind_cublas) {
                        if (!mh1_cublas_available())
                            throw module_error(path, "MH1 "+direction+" phase "
                                +suffix+" needs a cuBLAS build");
                        if (descriptor_counts[index] <= 0)
                            throw module_error(path, "MH1 "+direction+" phase "
                                +suffix+" has no descriptor");
                        auto& cublas = state->mh1_cublas_phases[index];
                        cublas.name = name;
                        const auto bytes = read_values<std::byte>(path, module,
                            (name+"_desc_v1").c_str(),
                            static_cast<std::size_t>(descriptor_counts[index])
                                *sizeof(Mh1CublasDescriptor));
                        const auto bind = read_values<std::int32_t>(path, module,
                            (name+"_bind_v1").c_str(), 3);
                        cublas.bind = {bind[0], bind[1], bind[2]};
                        try {
                            cublas.descriptors =
                                mh1_cublas_descriptors(bytes, kind, name);
                            admit_mh1_cublas_phase(reverse, suffix, kind,
                                cublas.bind, expectation.scalar_size,
                                cublas.descriptors);
                        } catch (const std::invalid_argument& error) {
                            throw module_error(path, error.what());
                        }
                        if (kind == mh1_phase_kind_cublas_epilogue) {
                            CUfunction epilogue = nullptr;
                            check_backend(cuModuleGetFunction(&epilogue, module,
                                (name+"_epilogue").c_str()),
                                "cuModuleGetFunction(MH1 "+direction
                                +" phase epilogue)");
                            cublas.epilogue = reinterpret_cast<void*>(epilogue);
                        }
                        state->mh1_has_cublas_phase = true;
                    }
                    if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")
                        && (suffix == "linear_up_gemm"
                            || suffix.rfind("linear_up_gemm_wave", 0) == 0)) {
                        if (kind != 1 && kind != mh1_phase_kind_cublas)
                            throw module_error(path,
                                "MH1 fold linear_up phase is not a GEMM");
                        state->mh1_fold_phase_indices.push_back(index);
                    }
                }
                // Task 3d/4d: an artifact exports the tile twin of the entry
                // this route launches. It is a secondary family: its absence
                // leaves a tiled packet refused by name in the launcher. The
                // first `mh1_phase_count` tile phases share this family's
                // suffixes, kinds and cuBLAS descriptors/binds (a tile is a
                // launch-side row pair); the reverse may append tiled-only
                // node phases (the full-N boundary gather).
                {
                    const std::string tile_stem = stem + "_tile";
                    CUfunction tile_entry = nullptr;
                    const auto tile_lookup = cuModuleGetFunction(
                        &tile_entry, module, tile_stem.c_str());
                    if (tile_lookup == CUDA_SUCCESS) {
                        state->mh1_tile_phase_count =
                            read_value<std::int32_t>(path, module,
                                (tile_stem+"_phase_count_v1").c_str());
                        if (state->mh1_tile_phase_count
                            <= 0
                            || state->mh1_tile_phase_count
                                < state->mh1_phase_count)
                            throw module_error(path,
                                "MH1 "+direction+" tile phase count does not "
                                "cover its untiled family");
                        state->mh1_tile_phase_kind =
                            read_values<std::int32_t>(path, module,
                                (tile_stem+"_phase_kind_v1").c_str(),
                                state->mh1_tile_phase_count);
                        state->mh1_tile_phase_threads =
                            read_values<std::int32_t>(path, module,
                                (tile_stem+"_phase_threads_v1").c_str(),
                                state->mh1_tile_phase_count);
                        for (std::int32_t width : state->mh1_tile_phase_threads)
                            if (width <= 0 || width > 1024)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase thread "
                                    "width is invalid");
                        for (std::int32_t kind : state->mh1_tile_phase_kind)
                            if (kind < 0 || kind > mh1_phase_kind_cublas_epilogue)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase kind is "
                                    "invalid");
                        const auto tile_names = read_values<char>(path, module,
                            (tile_stem+"_phase_names_v1").c_str(),
                            static_cast<std::size_t>(
                                state->mh1_tile_phase_count)
                                *mh1_reverse_phase_name_width);
                        state->mh1_tile_phase_entries.resize(
                            state->mh1_tile_phase_count);
                        state->mh1_tile_epilogue_entries.assign(
                            static_cast<std::size_t>(
                                state->mh1_tile_phase_count), nullptr);
                        for (std::int32_t index = 0;
                             index < state->mh1_tile_phase_count; ++index) {
                            const auto begin = tile_names.begin()
                                +index*mh1_reverse_phase_name_width;
                            const auto end = std::find(begin,
                                begin+mh1_reverse_phase_name_width, '\0');
                            if (end == begin
                                || end == begin+mh1_reverse_phase_name_width)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase name is "
                                    "invalid");
                            const std::string suffix(begin, end);
                            const std::int32_t kind =
                                state->mh1_tile_phase_kind[index];
                            if (index < state->mh1_phase_count) {
                                const auto ubegin = phase_names.begin()
                                    +index*mh1_reverse_phase_name_width;
                                const auto uend = std::find(ubegin,
                                    ubegin+mh1_reverse_phase_name_width, '\0');
                                if (suffix != std::string(ubegin, uend))
                                    throw module_error(path,
                                        "MH1 "+direction+" tile phase order "
                                        "does not match its untiled family");
                                if (kind != state->mh1_phase_kind[index])
                                    throw module_error(path,
                                        "MH1 "+direction+" tile phase kind does "
                                        "not match its untiled family");
                            } else if (kind >= mh1_phase_kind_cublas) {
                                // A tiled-only phase has no untiled descriptor
                                // or bind to read; only node kernels extend
                                // the family.
                                throw module_error(path,
                                    "MH1 "+direction+" tiled-only phase '"
                                    +suffix+"' must be a node kernel");
                            }
                            const std::string name = tile_stem+"_phase"
                                +std::to_string(index)+"_"+suffix;
                            CUfunction phase = nullptr;
                            check_backend(cuModuleGetFunction(&phase, module,
                                name.c_str()),
                                "cuModuleGetFunction(MH1 "+direction
                                +" tile phase)");
                            state->mh1_tile_phase_entries[index] =
                                reinterpret_cast<void*>(phase);
                            if (kind == mh1_phase_kind_cublas_epilogue) {
                                CUfunction epilogue = nullptr;
                                check_backend(cuModuleGetFunction(&epilogue,
                                    module, (name+"_epilogue").c_str()),
                                    "cuModuleGetFunction(MH1 "+direction
                                    +" tile phase epilogue)");
                                state->mh1_tile_epilogue_entries[index] =
                                    reinterpret_cast<void*>(epilogue);
                            }
                        }
                    } else if (tile_lookup != CUDA_ERROR_NOT_FOUND) {
                        check_backend(tile_lookup,
                            "cuModuleGetFunction(MH1 "+direction+" tile entry)");
                    }
                }
                if (state->mh1_has_cublas_phase)
                    state->mh1_cublas = std::make_unique<Mh1CublasPhaseExecutor>();
                if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")
                    && state->mh1_fold_phase_indices.empty())
                    throw module_error(path,
                        "MH1 h1_reverse exports no linear_up GEMM phase for fold");
                // Task 6e: the h1 reverse artifact also exports the device
                // twin of the staged fold's tile entry (its per-tile join).
                // Secondary: absence keeps a tiled fold refused by name in
                // the launcher instead of running the untiled fold over a
                // tile.
                if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")) {
                    // A SIMT fold must own the transpose as well as the join.
                    // Never accept an older join-only kernel for that role.
                    const auto first = state->mh1_fold_phase_indices.front();
                    const std::string fold_tile = stem
                        + (state->mh1_phase_kind[first] == 1
                            ? "_fold_tile_simt" : "_fold_tile");
                    CUfunction tile = nullptr;
                    const auto tile_lookup =
                        cuModuleGetFunction(&tile, module, fold_tile.c_str());
                    if (tile_lookup == CUDA_SUCCESS)
                        state->mh1_fold_tile_entry =
                            reinterpret_cast<void*>(tile);
                    else if (tile_lookup != CUDA_ERROR_NOT_FOUND)
                        check_backend(tile_lookup,
                            "cuModuleGetFunction(MH1 fold tile entry)");
                }
            }
            // Task 7d: a radial reverse artifact also exports the
            // receiver-sliced twin of its declared entry. Secondary: absence
            // keeps a tiled radial reverse refused by name in the launcher
            // instead of launching the untiled entry over a receiver slice.
            const bool radial_reverse = state->mh1_stage_code%2u == 1u
                && mh1_pipeline::mh1_stage_code_kind(state->mh1_stage_code)
                == SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1;
            if (radial_reverse) {
                const std::string radial_tile =
                    "symmetrix_mh1_"+std::string(expectation.stage)+"_tile";
                CUfunction tile = nullptr;
                const auto tile_lookup =
                    cuModuleGetFunction(&tile, module, radial_tile.c_str());
                if (tile_lookup == CUDA_SUCCESS)
                    state->mh1_radial_tile_entry =
                        reinterpret_cast<void*>(tile);
                else if (tile_lookup != CUDA_ERROR_NOT_FOUND)
                    check_backend(tile_lookup,
                        "cuModuleGetFunction(MH1 radial reverse tile entry)");
            }
            // M4.4 5A: the layer-0 r0/h0 forward artifacts additionally
            // export their factored entry (and, for h0, its complete phase
            // family). Both are secondary entries: absence keeps the explicit
            // factored route on the named legacy fallback, while a present
            // factored entry with an incomplete phase family is refused.
            const bool factored_forward = state->mh1_stage_code%2u == 0u
                && (expectation.stage == "r0_forward"
                    || expectation.stage == "h0_forward");
            const bool factored_reverse = state->mh1_stage_code%2u == 1u
                && (expectation.stage == "r0_reverse"
                    || expectation.stage == "h0_reverse");
            if (factored_forward || factored_reverse) {
                const std::string stem =
                    "symmetrix_mh1_"+std::string(expectation.stage);
                CUfunction factored = nullptr;
                if (cuModuleGetFunction(&factored, module, stem.c_str())
                    == CUDA_SUCCESS)
                    state->mh1_factored_entry =
                        reinterpret_cast<void*>(factored);
                if (state->mh1_factored_entry != nullptr
                    && (expectation.stage == "h0_forward"
                        || expectation.stage == "h0_reverse")) {
                    state->mh1_factored_phase_count =
                        read_value<std::int32_t>(path, module,
                            (stem+"_phase_count_v1").c_str());
                    if (state->mh1_factored_phase_count <= 0)
                        throw module_error(path,
                            "MH1 factored phase sequence is empty");
                    state->mh1_factored_phase_kind = read_values<std::int32_t>(
                        path, module, (stem+"_phase_kind_v1").c_str(),
                        state->mh1_factored_phase_count);
                    try {
                        state->mh1_factored_phase_threads =
                            read_values<std::int32_t>(path, module,
                                (stem+"_phase_threads_v1").c_str(),
                                state->mh1_factored_phase_count);
                    } catch (const std::exception&) {
                        state->mh1_factored_phase_threads.assign(
                            static_cast<std::size_t>(
                                state->mh1_factored_phase_count),
                            mh1_node_program_threads);
                    }
                    for (std::int32_t width : state->mh1_factored_phase_threads)
                        if (width <= 0 || width > 1024)
                            throw module_error(path,
                                "MH1 factored phase thread width is invalid");
                    const auto names = read_values<char>(path, module,
                        (stem+"_phase_names_v1").c_str(),
                        static_cast<std::size_t>(
                            state->mh1_factored_phase_count)
                            *mh1_reverse_phase_name_width);
                    const auto counts = read_values<std::int32_t>(path, module,
                        (stem+"_phase_desc_count_v1").c_str(),
                        state->mh1_factored_phase_count);
                    state->mh1_factored_phase_entries.resize(
                        state->mh1_factored_phase_count);
                    state->mh1_factored_cublas_phases.resize(
                        state->mh1_factored_phase_count);
                    for (std::int32_t index = 0;
                         index < state->mh1_factored_phase_count; ++index) {
                        const std::int32_t kind =
                            state->mh1_factored_phase_kind[index];
                        if (kind < 0
                            || kind > mh1_phase_kind_cublas_epilogue)
                            throw module_error(path,
                                "MH1 factored phase kind is invalid");
                        const auto begin = names.begin()
                            +index*mh1_reverse_phase_name_width;
                        const auto end = std::find(begin,
                            begin+mh1_reverse_phase_name_width, '\0');
                        if (end == begin
                            || end == begin+mh1_reverse_phase_name_width)
                            throw module_error(path,
                                "MH1 factored phase name is invalid");
                        const std::string suffix(begin, end);
                        const std::string name = stem+"_phase"
                            +std::to_string(index)+"_"+suffix;
                        CUfunction phase = nullptr;
                        check_backend(cuModuleGetFunction(&phase, module,
                            name.c_str()),
                            "cuModuleGetFunction(MH1 factored phase)");
                        state->mh1_factored_phase_entries[index] =
                            reinterpret_cast<void*>(phase);
                        if (kind >= mh1_phase_kind_cublas) {
                            if (!mh1_cublas_available())
                                throw module_error(path,
                                    "MH1 factored phase "+suffix
                                    +" needs a cuBLAS build");
                            if (counts[index] <= 0)
                                throw module_error(path,
                                    "MH1 factored phase "+suffix
                                    +" has no descriptor");
                            auto& cublas =
                                state->mh1_factored_cublas_phases[index];
                            cublas.name = name;
                            const auto bytes = read_values<std::byte>(
                                path, module,
                                (name+"_desc_v1").c_str(),
                                static_cast<std::size_t>(counts[index])
                                    *sizeof(Mh1CublasDescriptor));
                            const auto bind = read_values<std::int32_t>(
                                path, module, (name+"_bind_v1").c_str(), 3);
                            cublas.bind = {bind[0], bind[1], bind[2]};
                            try {
                                cublas.descriptors = mh1_cublas_descriptors(
                                    bytes, kind, name);
                                admit_mh1_cublas_phase(factored_reverse, suffix, kind,
                                    cublas.bind, expectation.scalar_size,
                                    cublas.descriptors);
                            } catch (const std::invalid_argument& error) {
                                throw module_error(path, error.what());
                            }
                            if (kind == mh1_phase_kind_cublas_epilogue) {
                                CUfunction epilogue = nullptr;
                                check_backend(cuModuleGetFunction(&epilogue,
                                    module, (name+"_epilogue").c_str()),
                                    "cuModuleGetFunction(MH1 factored "
                                    "forward phase epilogue)");
                                cublas.epilogue =
                                    reinterpret_cast<void*>(epilogue);
                            }
                            state->mh1_has_factored_cublas_phase = true;
                        }
                    }
                    if (state->mh1_has_factored_cublas_phase
                        && state->mh1_cublas == nullptr)
                        state->mh1_cublas =
                            std::make_unique<Mh1CublasPhaseExecutor>();
                }
            }
            return OperatorModule(std::move(state), std::move(path));
        }
        state->scalar_size = expectation.scalar_size;
        state->input_components = expectation.input_components;
        state->output_components = expectation.output_components;
        state->kind = read_value<std::uint32_t>(
            path, module, "symmetrix_operator_kind_v1");
        state->capabilities = read_value<std::uint32_t>(
            path, module, "symmetrix_operator_capabilities_v1");
        state->threads_per_block = read_value<std::int32_t>(
            path, module, "symmetrix_operator_threads_v1");
        state->artifact_id = read_text(
            path, module, "symmetrix_operator_artifact_id_v1");
        state->structure_fingerprint = read_text(
            path, module, "symmetrix_operator_structure_fingerprint_v1");
        state->target = read_text(
            path, module, "symmetrix_operator_target_v1");
        // Reject a module of the wrong operator family before reading
        // family-specific identity symbols that it is not required to export.
        validate_kind_identity(path, *state, expectation);
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1) {
            state->schedule_revision = read_value<std::int32_t>(
                path, module, "symmetrix_operator_schedule_revision_v1");
            state->persistent_blocks_per_compute_unit = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_persistent_blocks_per_compute_unit_v1");
            state->r0_channels = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_channels_v1");
            state->r0_l_max = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_l_max_v1");
            state->r0_harmonic_count = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_harmonic_count_v1");
            state->r0_edge_weight_mode = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_edge_weight_mode_v1");
            state->r0_compatibility_version = read_value<std::uint32_t>(
                path, module,
                "symmetrix_operator_r0_compatibility_version_v1");
            state->r0_schedule = read_text(
                path, module, "symmetrix_operator_r0_schedule_v1");
            state->r0_density_extent_multiplier = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_extent_multiplier_v1");
            state->r0_density_owners_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_owners_per_block_v1");
            state->r0_density_threads_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_threads_per_block_v1");
            state->r0_density_persistent = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_density_persistent_v1");
            state->r0_forward_extent_multiplier = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_extent_multiplier_v1");
            state->r0_forward_owners_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_owners_per_block_v1");
            state->r0_forward_threads_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_threads_per_block_v1");
            state->r0_forward_persistent = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_forward_persistent_v1");
            state->r0_reverse_prepare_extent_multiplier =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_extent_multiplier_v1");
            state->r0_reverse_prepare_owners_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_owners_per_block_v1");
            state->r0_reverse_prepare_threads_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_threads_per_block_v1");
            state->r0_reverse_prepare_persistent = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_reverse_prepare_persistent_v1");
            state->r0_coordinate_reverse_extent_multiplier =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_extent_multiplier_v1");
            state->r0_coordinate_reverse_owners_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_owners_per_block_v1");
            state->r0_coordinate_reverse_threads_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_threads_per_block_v1");
            state->r0_coordinate_reverse_persistent = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_coordinate_reverse_persistent_v1");
        } else {
            state->schedule_revision = read_value<std::int32_t>(
                path, module, "symmetrix_operator_schedule_revision_v1");
            state->channel_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_channel_tile_v1");
            state->forward_node_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_forward_node_tile_v1");
            state->forward_component_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_forward_component_tile_v1");
            state->reverse_node_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_reverse_node_tile_v1");
            state->reverse_component_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_reverse_component_tile_v1");
            state->logical_tiles_per_block = read_value<std::int32_t>(
                path, module, "symmetrix_operator_logical_tiles_per_block_v1");
        }
        validate_identity(
            path, *state, expectation,
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1"),
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1"),
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_input_components_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_output_components_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_correlation_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_term_count_v1"));
        CUfunction forward = nullptr;
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M0_V1
            || expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M1_V1) {
            CUfunction reverse = nullptr;
            const bool is_m1 =
                expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M1_V1;
            check_backend(
                cuModuleGetFunction(
                    &forward, module,
                    is_m1 ? "symmetrix_m1_forward_v1"
                          : "symmetrix_m0_forward_v1"),
                is_m1 ? "cuModuleGetFunction(M1 forward)"
                      : "cuModuleGetFunction(M0 forward)");
            check_backend(
                cuModuleGetFunction(
                    &reverse, module,
                    is_m1 ? "symmetrix_m1_reverse_v1"
                          : "symmetrix_m0_reverse_v1"),
                is_m1 ? "cuModuleGetFunction(M1 reverse)"
                      : "cuModuleGetFunction(M0 reverse)");
            state->reverse = reinterpret_cast<void*>(reverse);
        } else {
            CUfunction density_prepare = nullptr;
            CUfunction reverse_prepare = nullptr;
            CUfunction coordinate_reverse = nullptr;
            check_backend(cuModuleGetFunction(
                &density_prepare, module, "symmetrix_r0_density_prepare_v1"),
                "cuModuleGetFunction(R0 density prepare)");
            check_backend(cuModuleGetFunction(
                &forward, module, "symmetrix_r0_forward_v1"),
                "cuModuleGetFunction(R0 forward)");
            check_backend(cuModuleGetFunction(
                &reverse_prepare, module, "symmetrix_r0_reverse_prepare_v1"),
                "cuModuleGetFunction(R0 reverse prepare)");
            check_backend(cuModuleGetFunction(
                &coordinate_reverse, module,
                "symmetrix_r0_coordinate_reverse_v1"),
                "cuModuleGetFunction(R0 coordinate reverse)");
            state->density_prepare = reinterpret_cast<void*>(density_prepare);
            state->reverse_prepare = reinterpret_cast<void*>(reverse_prepare);
            state->coordinate_reverse = reinterpret_cast<void*>(coordinate_reverse);
            if (state->capabilities
                    & SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2) {
                CUfunction prepared_forward = nullptr;
                CUfunction prepared_coordinate_reverse = nullptr;
                check_backend(cuModuleGetFunction(
                    &prepared_forward, module,
                    "symmetrix_r0_forward_prepared_v2"),
                    "cuModuleGetFunction(R0 prepared forward)");
                check_backend(cuModuleGetFunction(
                    &prepared_coordinate_reverse, module,
                    "symmetrix_r0_coordinate_reverse_prepared_v2"),
                    "cuModuleGetFunction(R0 prepared coordinate reverse)");
                state->prepared_forward =
                    reinterpret_cast<void*>(prepared_forward);
                state->prepared_coordinate_reverse =
                    reinterpret_cast<void*>(prepared_coordinate_reverse);
            }
        }
        state->forward = reinterpret_cast<void*>(forward);
        if (state->kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1)
            warm_r0_residency_cache(*state);
        return OperatorModule(std::move(state), std::move(path));
    } catch (...) {
        cuModuleUnload(module);
        throw;
    }
#elif defined(KOKKOS_ENABLE_HIP)
    auto bytes = detail::PluginLoaderContext("HIP", path).read_elf_binary(
        "code object");
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1)
        validate_foundation_stage_cache(path, bytes, expectation);
    if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1)
        validate_mh1_stage_cache(path, bytes, expectation);
    int device = -1;
    check_backend(hipGetDevice(&device), "hipGetDevice");
    hipModule_t module = nullptr;
    check_backend(hipModuleLoadData(&module, bytes.data()), "hipModuleLoadData");
    try {
        auto state = std::make_unique<OperatorModuleState>();
        state->module = reinterpret_cast<void*>(module);
        state->owner = reinterpret_cast<void*>(static_cast<std::intptr_t>(device));
        if (expectation.kind
                == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1) {
            state->kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_kind_v1");
            const auto abi = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1");
            const auto scalar_kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1");
            const auto scalar_size = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1");
            state->artifact_id = read_text(
                path, module, "symmetrix_operator_artifact_id_v1");
            state->structure_fingerprint = read_text(
                path, module, "symmetrix_operator_structure_fingerprint_v1");
            state->target = read_text(
                path, module, "symmetrix_operator_target_v1");
            state->metadata = read_text_optional(
                path, module, "symmetrix_stage_metadata_v1");
            if (!expectation.stage_key.empty() && state->metadata.empty())
                throw module_error(
                    path, "source-keyed stage artifact carries no metadata");
            if (state->kind != expectation.kind
                || abi != SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1
                || scalar_kind != expectation.scalar_kind
                || scalar_size != expectation.scalar_size)
                throw module_error(path, "foundation stage ABI identity does not match");
            // The module's declared width drives the launch packet's
            // span checks; the identity comparison above pinned it to the
            // build request.
            state->scalar_size = scalar_size;
            load_foundation_stage_metadata(path, module, *state, expectation);
            return OperatorModule(std::move(state), std::move(path));
        }
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1) {
            state->kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_kind_v1");
            const auto abi = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1");
            const auto scalar_kind = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1");
            const auto scalar_size = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1");
            const auto stage_code = read_value<std::uint32_t>(
                path, module, "symmetrix_operator_stage_code_v1");
            state->artifact_id = read_text(
                path, module, "symmetrix_operator_artifact_id_v1");
            state->structure_fingerprint = read_text(
                path, module, "symmetrix_operator_structure_fingerprint_v1");
            state->target = read_text(
                path, module, "symmetrix_operator_target_v1");
            state->metadata = read_text_optional(
                path, module, "symmetrix_stage_metadata_v1");
            if (!expectation.stage_key.empty() && state->metadata.empty())
                throw module_error(
                    path, "source-keyed stage artifact carries no metadata");
            validate_mh1_stage_identity(path, *state, expectation, abi,
                scalar_kind, scalar_size, stage_code);
            validate_mh1_stage_descriptor(path, *state, expectation,
                read_text(path, module, "symmetrix_mh1_stage_descriptor_v1"),
                read_text(path, module, "symmetrix_mh1_stage_topology_v1"));
            // Single-entry proof: the one declared entry point must resolve in
            // this HIP module. The artifact's `__global__` kernel is launched
            // by value through the device dispatch in the launch bindings.
            hipFunction_t entry = nullptr;
            check_backend(hipModuleGetFunction(&entry, module,
                std::string(expectation.expected_entry_point).c_str()),
                "hipModuleGetFunction(MH1 stage)");
            state->mh1_entry = reinterpret_cast<void*>(entry);
            // Resolve the complete init/GEMM/finalize family before admission.
            // A legacy serial-only artifact is not a device fallback.
            const auto code = static_cast<std::uint32_t>(state->mh1_stage_code);
            const bool node_program =
                mh1_pipeline::mh1_stage_code_kind(code)
                == SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1;
            // M2.1: only layer 1's forward still owns an up interlude; layer
            // 0 gathers its up rows from the reduced per-element table.
            const auto node_program_layer =
                mh1_pipeline::mh1_stage_code_layer(code);
            if (node_program && code%2u == 0u && node_program_layer != 0u) {
                const std::string interlude =
                    "symmetrix_mh1_"+std::string(expectation.stage)
                    +"_up_interlude";
                state->mh1_up_interlude_count = read_value<std::int32_t>(
                    path, module, (interlude+"_count_v1").c_str());
                const std::int32_t count = state->mh1_up_interlude_count;
                if (count < 2)
                    throw module_error(path, "MH1 up interlude is incomplete");
                state->mh1_up_interlude_kind = read_values<std::int32_t>(
                    path, module, (interlude+"_kind_v1").c_str(), count);
                const auto names = read_values<char>(path, module,
                    (interlude+"_names_v1").c_str(),
                    static_cast<std::size_t>(count)*mh1_reverse_phase_name_width);
                const auto descriptor_counts = read_values<std::int32_t>(path,
                    module, (interlude+"_desc_count_v1").c_str(), count);
                state->mh1_up_interlude_entries.resize(count);
                state->mh1_up_interlude_cublas_phases.resize(count);
                for (std::int32_t index = 0; index < count; ++index) {
                    const auto begin = names.begin()
                        +index*mh1_reverse_phase_name_width;
                    const auto end = std::find(begin,
                        begin+mh1_reverse_phase_name_width, '\0');
                    if (end == begin+mh1_reverse_phase_name_width || end == begin)
                        throw module_error(path, "MH1 up interlude name is invalid");
                    const std::string suffix(begin, end);
                    const std::string expected = index == 0 ? "init"
                        : index == count-1 ? "finalize"
                        : index == 1 ? "gemm"
                        : "gemm_wave"+std::to_string(index-1);
                    const std::int32_t kind =
                        state->mh1_up_interlude_kind[index];
                    const bool endpoint = index == 0 || index == count-1;
                    if (suffix != expected
                        || (endpoint ? kind != 0
                            : (kind != 1 && kind != mh1_phase_kind_cublas)))
                        throw module_error(path,
                            "MH1 up interlude phase order is invalid");
                    const std::string name = interlude+"_"+suffix;
                    hipFunction_t phase = nullptr;
                    check_backend(hipModuleGetFunction(&phase, module, name.c_str()),
                        "hipModuleGetFunction(MH1 up interlude phase)");
                    state->mh1_up_interlude_entries[index] =
                        reinterpret_cast<void*>(phase);
                    if (kind == mh1_phase_kind_cublas) {
                        if (!mh1_cublas_available())
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" needs a HIP build linked with rocBLAS");
                        if (expectation.scalar_size != sizeof(float))
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" requires an FP32 artifact");
                        if (descriptor_counts[index] <= 0)
                            throw module_error(path, "MH1 up interlude phase "
                                +suffix+" has no descriptor");
                        auto& cublas =
                            state->mh1_up_interlude_cublas_phases[index];
                        cublas.name = name;
                        try {
                            const auto bytes = read_values<std::byte>(path, module,
                                (name+"_desc_v1").c_str(),
                                static_cast<std::size_t>(descriptor_counts[index])
                                    *sizeof(Mh1CublasDescriptor));
                            cublas.descriptors =
                                mh1_cublas_descriptors(bytes, kind, name);
                        } catch (const std::invalid_argument& error) {
                            throw module_error(path, error.what());
                        }
                        state->mh1_has_cublas_phase = true;
                    }
                }
            }
            if (node_program) {
                const bool reverse = code%2u == 1u;
                const std::string direction = reverse ? "reverse" : "forward";
                const std::string stem = std::string(expectation.expected_entry_point);
                state->mh1_phase_count = read_value<std::int32_t>(path, module,
                    (stem+"_phase_count_v1").c_str());
                if (state->mh1_phase_count <= 0)
                    throw module_error(path, "MH1 "+direction+" phase sequence is empty");
                state->mh1_phase_kind = read_values<std::int32_t>(path, module,
                    (stem+"_phase_kind_v1").c_str(), state->mh1_phase_count);
                try {
                    state->mh1_phase_threads = read_values<std::int32_t>(
                        path, module, (stem+"_phase_threads_v1").c_str(),
                        state->mh1_phase_count);
                } catch (const std::exception&) {
                    state->mh1_phase_threads.assign(
                        static_cast<std::size_t>(state->mh1_phase_count),
                        mh1_node_program_threads);
                }
                for (std::int32_t width : state->mh1_phase_threads)
                    if (width <= 0 || width > 1024)
                        throw module_error(path,
                            "MH1 "+direction+" phase thread width is invalid");
                if (reverse) {
                    state->mh1_reverse_panel_count = read_value<std::int32_t>(
                        path, module, (stem+"_panel_count_v1").c_str());
                    if (state->mh1_reverse_panel_count <= 0)
                        throw module_error(path, "MH1 reverse panel arena is empty");
                }
                const auto phase_names = read_values<char>(path, module,
                    (stem+"_phase_names_v1").c_str(),
                    static_cast<std::size_t>(state->mh1_phase_count)
                        *mh1_reverse_phase_name_width);
                const auto descriptor_counts = read_values<std::int32_t>(path,
                    module, (stem+"_phase_desc_count_v1").c_str(),
                    state->mh1_phase_count);
                state->mh1_phase_entries.resize(state->mh1_phase_count);
                state->mh1_cublas_phases.resize(state->mh1_phase_count);
                for (std::int32_t index = 0; index < state->mh1_phase_count; ++index) {
                    const std::int32_t kind = state->mh1_phase_kind[index];
                    if (kind < 0 || kind > mh1_phase_kind_cublas_epilogue)
                        throw module_error(path, "MH1 "+direction+" phase kind is invalid");
                    const auto begin = phase_names.begin()
                        +index*mh1_reverse_phase_name_width;
                    const auto end = std::find(begin,
                        begin+mh1_reverse_phase_name_width, '\0');
                    if (end == begin+mh1_reverse_phase_name_width || end == begin)
                        throw module_error(path, "MH1 "+direction+" phase name is invalid");
                    const std::string suffix(begin, end);
                    const std::string name = stem+"_phase"+std::to_string(index)
                        +"_"+suffix;
                    // Every phase resolves its kernel: for kind 2/3 it is the
                    // in-artifact SIMT reference the production walk skips.
                    hipFunction_t phase = nullptr;
                    check_backend(hipModuleGetFunction(&phase, module, name.c_str()),
                        "hipModuleGetFunction(MH1 "+direction+" phase)");
                    state->mh1_phase_entries[index] = reinterpret_cast<void*>(phase);
                    if (kind >= mh1_phase_kind_cublas) {
                        if (!mh1_cublas_available())
                            throw module_error(path, "MH1 "+direction+" phase "
                                +suffix+" needs a HIP build linked with rocBLAS");
                        if (descriptor_counts[index] <= 0)
                            throw module_error(path, "MH1 "+direction+" phase "
                                +suffix+" has no descriptor");
                        auto& cublas = state->mh1_cublas_phases[index];
                        cublas.name = name;
                        const auto bytes = read_values<std::byte>(path, module,
                            (name+"_desc_v1").c_str(),
                            static_cast<std::size_t>(descriptor_counts[index])
                                *sizeof(Mh1CublasDescriptor));
                        const auto bind = read_values<std::int32_t>(path, module,
                            (name+"_bind_v1").c_str(), 3);
                        cublas.bind = {bind[0], bind[1], bind[2]};
                        try {
                            cublas.descriptors =
                                mh1_cublas_descriptors(bytes, kind, name);
                            admit_mh1_cublas_phase(reverse, suffix, kind,
                                cublas.bind, expectation.scalar_size,
                                cublas.descriptors);
                        } catch (const std::invalid_argument& error) {
                            throw module_error(path, error.what());
                        }
                        if (kind == mh1_phase_kind_cublas_epilogue) {
                            hipFunction_t epilogue = nullptr;
                            check_backend(hipModuleGetFunction(&epilogue, module,
                                (name+"_epilogue").c_str()),
                                "hipModuleGetFunction(MH1 "+direction
                                +" phase epilogue)");
                            cublas.epilogue = reinterpret_cast<void*>(epilogue);
                        }
                        state->mh1_has_cublas_phase = true;
                    }
                    if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")
                        && (suffix == "linear_up_gemm"
                            || suffix.rfind("linear_up_gemm_wave", 0) == 0)) {
                        if (kind != 1 && kind != mh1_phase_kind_cublas)
                            throw module_error(path,
                                "MH1 fold linear_up phase is not a GEMM");
                        state->mh1_fold_phase_indices.push_back(index);
                    }
                }
                // Task 3d/4d: the same secondary tile family as the CUDA arm.
                {
                    const std::string tile_stem = stem + "_tile";
                    hipFunction_t tile_entry = nullptr;
                    const auto tile_lookup = hipModuleGetFunction(
                        &tile_entry, module, tile_stem.c_str());
                    if (tile_lookup == hipSuccess) {
                        state->mh1_tile_phase_count =
                            read_value<std::int32_t>(path, module,
                                (tile_stem+"_phase_count_v1").c_str());
                        if (state->mh1_tile_phase_count
                            <= 0
                            || state->mh1_tile_phase_count
                                < state->mh1_phase_count)
                            throw module_error(path,
                                "MH1 "+direction+" tile phase count does not "
                                "cover its untiled family");
                        state->mh1_tile_phase_kind =
                            read_values<std::int32_t>(path, module,
                                (tile_stem+"_phase_kind_v1").c_str(),
                                state->mh1_tile_phase_count);
                        state->mh1_tile_phase_threads =
                            read_values<std::int32_t>(path, module,
                                (tile_stem+"_phase_threads_v1").c_str(),
                                state->mh1_tile_phase_count);
                        for (std::int32_t width : state->mh1_tile_phase_threads)
                            if (width <= 0 || width > 1024)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase thread "
                                    "width is invalid");
                        for (std::int32_t kind : state->mh1_tile_phase_kind)
                            if (kind < 0 || kind > mh1_phase_kind_cublas_epilogue)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase kind is "
                                    "invalid");
                        const auto tile_names = read_values<char>(path, module,
                            (tile_stem+"_phase_names_v1").c_str(),
                            static_cast<std::size_t>(
                                state->mh1_tile_phase_count)
                                *mh1_reverse_phase_name_width);
                        state->mh1_tile_phase_entries.resize(
                            state->mh1_tile_phase_count);
                        state->mh1_tile_epilogue_entries.assign(
                            static_cast<std::size_t>(
                                state->mh1_tile_phase_count), nullptr);
                        for (std::int32_t index = 0;
                             index < state->mh1_tile_phase_count; ++index) {
                            const auto begin = tile_names.begin()
                                +index*mh1_reverse_phase_name_width;
                            const auto end = std::find(begin,
                                begin+mh1_reverse_phase_name_width, '\0');
                            if (end == begin
                                || end == begin+mh1_reverse_phase_name_width)
                                throw module_error(path,
                                    "MH1 "+direction+" tile phase name is "
                                    "invalid");
                            const std::string suffix(begin, end);
                            const std::int32_t kind =
                                state->mh1_tile_phase_kind[index];
                            if (index < state->mh1_phase_count) {
                                const auto ubegin = phase_names.begin()
                                    +index*mh1_reverse_phase_name_width;
                                const auto uend = std::find(ubegin,
                                    ubegin+mh1_reverse_phase_name_width, '\0');
                                if (suffix != std::string(ubegin, uend))
                                    throw module_error(path,
                                        "MH1 "+direction+" tile phase order "
                                        "does not match its untiled family");
                                if (kind != state->mh1_phase_kind[index])
                                    throw module_error(path,
                                        "MH1 "+direction+" tile phase kind does "
                                        "not match its untiled family");
                            } else if (kind >= mh1_phase_kind_cublas) {
                                throw module_error(path,
                                    "MH1 "+direction+" tiled-only phase '"
                                    +suffix+"' must be a node kernel");
                            }
                            const std::string name = tile_stem+"_phase"
                                +std::to_string(index)+"_"+suffix;
                            hipFunction_t phase = nullptr;
                            check_backend(hipModuleGetFunction(&phase, module,
                                name.c_str()),
                                "hipModuleGetFunction(MH1 "+direction
                                +" tile phase)");
                            state->mh1_tile_phase_entries[index] =
                                reinterpret_cast<void*>(phase);
                            if (kind == mh1_phase_kind_cublas_epilogue) {
                                hipFunction_t epilogue = nullptr;
                                check_backend(hipModuleGetFunction(&epilogue,
                                    module, (name+"_epilogue").c_str()),
                                    "hipModuleGetFunction(MH1 "+direction
                                    +" tile phase epilogue)");
                                state->mh1_tile_epilogue_entries[index] =
                                    reinterpret_cast<void*>(epilogue);
                            }
                        }
                    } else if (tile_lookup == hipErrorNotFound) {
                        (void)hipGetLastError();
                    } else {
                        check_backend(tile_lookup,
                            "hipModuleGetFunction(MH1 "+direction+" tile entry)");
                    }
                }
                if (state->mh1_has_cublas_phase)
                    state->mh1_cublas = std::make_unique<Mh1CublasPhaseExecutor>();
                if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")
                    && state->mh1_fold_phase_indices.empty())
                    throw module_error(path,
                        "MH1 h1_reverse exports no linear_up GEMM phase for fold");
                // Task 6e: the h1 reverse artifact also exports the device
                // twin of the staged fold's tile entry (its per-tile join).
                // Secondary: absence keeps a tiled fold refused by name in
                // the launcher instead of running the untiled fold over a
                // tile.
                if (reverse && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")) {
                    // A SIMT fold must own the transpose as well as the join.
                    // Never accept an older join-only kernel for that role.
                    const auto first = state->mh1_fold_phase_indices.front();
                    const std::string fold_tile = stem
                        + (state->mh1_phase_kind[first] == 1
                            ? "_fold_tile_simt" : "_fold_tile");
                    hipFunction_t tile = nullptr;
                    const auto tile_lookup =
                        hipModuleGetFunction(&tile, module, fold_tile.c_str());
                    if (tile_lookup == hipSuccess)
                        state->mh1_fold_tile_entry =
                            reinterpret_cast<void*>(tile);
                    else if (tile_lookup == hipErrorNotFound)
                        (void)hipGetLastError();
                    else
                        check_backend(tile_lookup,
                            "hipModuleGetFunction(MH1 fold tile entry)");
                }
            }
            // Task 7d: a radial reverse artifact also exports the
            // receiver-sliced twin of its declared entry. Secondary: absence
            // keeps a tiled radial reverse refused by name in the launcher
            // instead of launching the untiled entry over a receiver slice.
            const bool radial_reverse = state->mh1_stage_code%2u == 1u
                && mh1_pipeline::mh1_stage_code_kind(state->mh1_stage_code)
                == SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1;
            if (radial_reverse) {
                const std::string radial_tile =
                    "symmetrix_mh1_"+std::string(expectation.stage)+"_tile";
                hipFunction_t tile = nullptr;
                const auto tile_lookup =
                    hipModuleGetFunction(&tile, module, radial_tile.c_str());
                if (tile_lookup == hipSuccess)
                    state->mh1_radial_tile_entry =
                        reinterpret_cast<void*>(tile);
                else if (tile_lookup == hipErrorNotFound)
                    (void)hipGetLastError();
                else
                    check_backend(tile_lookup,
                        "hipModuleGetFunction(MH1 radial reverse tile entry)");
            }
            // M4.4 5A: the layer-0 r0/h0 forward artifacts additionally
            // export their factored entry (and, for h0, its complete phase
            // family). Both are secondary entries: absence keeps the explicit
            // factored route on the named legacy fallback, while a present
            // factored entry with an incomplete phase family is refused.
            const bool factored_forward = state->mh1_stage_code%2u == 0u
                && (expectation.stage == "r0_forward"
                    || expectation.stage == "h0_forward");
            const bool factored_reverse = state->mh1_stage_code%2u == 1u
                && (expectation.stage == "r0_reverse"
                    || expectation.stage == "h0_reverse");
            if (factored_forward || factored_reverse) {
                const std::string stem =
                    "symmetrix_mh1_"+std::string(expectation.stage);
                hipFunction_t factored = nullptr;
                const auto factored_lookup =
                    hipModuleGetFunction(&factored, module, stem.c_str());
                if (factored_lookup == hipSuccess)
                    state->mh1_factored_entry =
                        reinterpret_cast<void*>(factored);
                else if (factored_lookup == hipErrorNotFound)
                    (void)hipGetLastError();
                else
                    check_backend(factored_lookup,
                        "hipModuleGetFunction(MH1 factored entry)");
                if (state->mh1_factored_entry != nullptr
                    && (expectation.stage == "h0_forward"
                        || expectation.stage == "h0_reverse")) {
                    state->mh1_factored_phase_count =
                        read_value<std::int32_t>(path, module,
                            (stem+"_phase_count_v1").c_str());
                    if (state->mh1_factored_phase_count <= 0)
                        throw module_error(path,
                            "MH1 factored phase sequence is empty");
                    state->mh1_factored_phase_kind = read_values<std::int32_t>(
                        path, module, (stem+"_phase_kind_v1").c_str(),
                        state->mh1_factored_phase_count);
                    try {
                        state->mh1_factored_phase_threads =
                            read_values<std::int32_t>(path, module,
                                (stem+"_phase_threads_v1").c_str(),
                                state->mh1_factored_phase_count);
                    } catch (const std::exception&) {
                        state->mh1_factored_phase_threads.assign(
                            static_cast<std::size_t>(
                                state->mh1_factored_phase_count),
                            mh1_node_program_threads);
                    }
                    for (std::int32_t width : state->mh1_factored_phase_threads)
                        if (width <= 0 || width > 1024)
                            throw module_error(path,
                                "MH1 factored phase thread width is invalid");
                    const auto names = read_values<char>(path, module,
                        (stem+"_phase_names_v1").c_str(),
                        static_cast<std::size_t>(
                            state->mh1_factored_phase_count)
                            *mh1_reverse_phase_name_width);
                    const auto counts = read_values<std::int32_t>(path, module,
                        (stem+"_phase_desc_count_v1").c_str(),
                        state->mh1_factored_phase_count);
                    state->mh1_factored_phase_entries.resize(
                        state->mh1_factored_phase_count);
                    state->mh1_factored_cublas_phases.resize(
                        state->mh1_factored_phase_count);
                    for (std::int32_t index = 0;
                         index < state->mh1_factored_phase_count; ++index) {
                        const std::int32_t kind =
                            state->mh1_factored_phase_kind[index];
                        if (kind < 0
                            || kind > mh1_phase_kind_cublas_epilogue)
                            throw module_error(path,
                                "MH1 factored phase kind is invalid");
                        const auto begin = names.begin()
                            +index*mh1_reverse_phase_name_width;
                        const auto end = std::find(begin,
                            begin+mh1_reverse_phase_name_width, '\0');
                        if (end == begin
                            || end == begin+mh1_reverse_phase_name_width)
                            throw module_error(path,
                                "MH1 factored phase name is invalid");
                        const std::string suffix(begin, end);
                        const std::string name = stem+"_phase"
                            +std::to_string(index)+"_"+suffix;
                        hipFunction_t phase = nullptr;
                        check_backend(hipModuleGetFunction(&phase, module,
                            name.c_str()),
                            "hipModuleGetFunction(MH1 factored phase)");
                        state->mh1_factored_phase_entries[index] =
                            reinterpret_cast<void*>(phase);
                        if (kind >= mh1_phase_kind_cublas) {
                            if (!mh1_cublas_available())
                                throw module_error(path,
                                    "MH1 factored phase "+suffix
                                    +" needs a HIP build linked with rocBLAS");
                            if (counts[index] <= 0)
                                throw module_error(path,
                                    "MH1 factored phase "+suffix
                                    +" has no descriptor");
                            auto& cublas =
                                state->mh1_factored_cublas_phases[index];
                            cublas.name = name;
                            const auto bytes = read_values<std::byte>(
                                path, module,
                                (name+"_desc_v1").c_str(),
                                static_cast<std::size_t>(counts[index])
                                    *sizeof(Mh1CublasDescriptor));
                            const auto bind = read_values<std::int32_t>(
                                path, module, (name+"_bind_v1").c_str(), 3);
                            cublas.bind = {bind[0], bind[1], bind[2]};
                            try {
                                cublas.descriptors = mh1_cublas_descriptors(
                                    bytes, kind, name);
                                admit_mh1_cublas_phase(factored_reverse, suffix, kind,
                                    cublas.bind, expectation.scalar_size,
                                    cublas.descriptors);
                            } catch (const std::invalid_argument& error) {
                                throw module_error(path, error.what());
                            }
                            if (kind == mh1_phase_kind_cublas_epilogue) {
                                hipFunction_t epilogue = nullptr;
                                check_backend(hipModuleGetFunction(&epilogue,
                                    module, (name+"_epilogue").c_str()),
                                    "hipModuleGetFunction(MH1 factored "
                                    "forward phase epilogue)");
                                cublas.epilogue =
                                    reinterpret_cast<void*>(epilogue);
                            }
                            state->mh1_has_factored_cublas_phase = true;
                        }
                    }
                    if (state->mh1_has_factored_cublas_phase
                        && state->mh1_cublas == nullptr)
                        state->mh1_cublas =
                            std::make_unique<Mh1CublasPhaseExecutor>();
                }
            }
            return OperatorModule(std::move(state), std::move(path));
        }
        state->scalar_size = expectation.scalar_size;
        state->input_components = expectation.input_components;
        state->output_components = expectation.output_components;
        state->kind = read_value<std::uint32_t>(
            path, module, "symmetrix_operator_kind_v1");
        state->capabilities = read_value<std::uint32_t>(
            path, module, "symmetrix_operator_capabilities_v1");
        state->threads_per_block = read_value<std::int32_t>(
            path, module, "symmetrix_operator_threads_v1");
        state->artifact_id = read_text(
            path, module, "symmetrix_operator_artifact_id_v1");
        state->structure_fingerprint = read_text(
            path, module, "symmetrix_operator_structure_fingerprint_v1");
        state->target = read_text(
            path, module, "symmetrix_operator_target_v1");
        // Reject a module of the wrong operator family before reading
        // family-specific identity symbols that it is not required to export.
        validate_kind_identity(path, *state, expectation);
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1) {
            state->schedule_revision = read_value<std::int32_t>(
                path, module, "symmetrix_operator_schedule_revision_v1");
            state->persistent_blocks_per_compute_unit = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_persistent_blocks_per_compute_unit_v1");
            state->r0_channels = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_channels_v1");
            state->r0_l_max = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_l_max_v1");
            state->r0_harmonic_count = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_harmonic_count_v1");
            state->r0_edge_weight_mode = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_edge_weight_mode_v1");
            state->r0_compatibility_version = read_value<std::uint32_t>(
                path, module,
                "symmetrix_operator_r0_compatibility_version_v1");
            state->r0_schedule = read_text(
                path, module, "symmetrix_operator_r0_schedule_v1");
            state->r0_density_extent_multiplier = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_extent_multiplier_v1");
            state->r0_density_owners_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_owners_per_block_v1");
            state->r0_density_threads_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_density_threads_per_block_v1");
            state->r0_density_persistent = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_density_persistent_v1");
            state->r0_forward_extent_multiplier = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_extent_multiplier_v1");
            state->r0_forward_owners_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_owners_per_block_v1");
            state->r0_forward_threads_per_block = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_forward_threads_per_block_v1");
            state->r0_forward_persistent = read_value<std::int32_t>(
                path, module, "symmetrix_operator_r0_forward_persistent_v1");
            state->r0_reverse_prepare_extent_multiplier =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_extent_multiplier_v1");
            state->r0_reverse_prepare_owners_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_owners_per_block_v1");
            state->r0_reverse_prepare_threads_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_reverse_prepare_threads_per_block_v1");
            state->r0_reverse_prepare_persistent = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_reverse_prepare_persistent_v1");
            state->r0_coordinate_reverse_extent_multiplier =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_extent_multiplier_v1");
            state->r0_coordinate_reverse_owners_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_owners_per_block_v1");
            state->r0_coordinate_reverse_threads_per_block =
                read_value<std::int32_t>(
                    path, module,
                    "symmetrix_operator_r0_coordinate_reverse_threads_per_block_v1");
            state->r0_coordinate_reverse_persistent = read_value<std::int32_t>(
                path, module,
                "symmetrix_operator_r0_coordinate_reverse_persistent_v1");
        } else {
            state->schedule_revision = read_value<std::int32_t>(
                path, module, "symmetrix_operator_schedule_revision_v1");
            state->channel_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_channel_tile_v1");
            state->forward_node_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_forward_node_tile_v1");
            state->forward_component_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_forward_component_tile_v1");
            state->reverse_node_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_reverse_node_tile_v1");
            state->reverse_component_tile = read_value<std::int32_t>(
                path, module, "symmetrix_operator_reverse_component_tile_v1");
            state->logical_tiles_per_block = read_value<std::int32_t>(
                path, module, "symmetrix_operator_logical_tiles_per_block_v1");
        }
        validate_identity(
            path, *state, expectation,
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_abi_version_v1"),
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_kind_v1"),
            read_value<std::uint32_t>(
                path, module, "symmetrix_operator_scalar_size_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_input_components_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_output_components_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_correlation_v1"),
            read_value<std::int32_t>(
                path, module, "symmetrix_operator_term_count_v1"));
        hipFunction_t forward = nullptr;
        if (expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M0_V1
            || expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M1_V1) {
            hipFunction_t reverse = nullptr;
            const bool is_m1 =
                expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_M1_V1;
            check_backend(
                hipModuleGetFunction(
                    &forward, module,
                    is_m1 ? "symmetrix_m1_forward_v1"
                          : "symmetrix_m0_forward_v1"),
                is_m1 ? "hipModuleGetFunction(M1 forward)"
                      : "hipModuleGetFunction(M0 forward)");
            check_backend(
                hipModuleGetFunction(
                    &reverse, module,
                    is_m1 ? "symmetrix_m1_reverse_v1"
                          : "symmetrix_m0_reverse_v1"),
                is_m1 ? "hipModuleGetFunction(M1 reverse)"
                      : "hipModuleGetFunction(M0 reverse)");
            state->reverse = reinterpret_cast<void*>(reverse);
        } else {
            hipFunction_t density_prepare = nullptr;
            hipFunction_t reverse_prepare = nullptr;
            hipFunction_t coordinate_reverse = nullptr;
            check_backend(hipModuleGetFunction(
                &density_prepare, module, "symmetrix_r0_density_prepare_v1"),
                "hipModuleGetFunction(R0 density prepare)");
            check_backend(hipModuleGetFunction(
                &forward, module, "symmetrix_r0_forward_v1"),
                "hipModuleGetFunction(R0 forward)");
            check_backend(hipModuleGetFunction(
                &reverse_prepare, module, "symmetrix_r0_reverse_prepare_v1"),
                "hipModuleGetFunction(R0 reverse prepare)");
            check_backend(hipModuleGetFunction(
                &coordinate_reverse, module,
                "symmetrix_r0_coordinate_reverse_v1"),
                "hipModuleGetFunction(R0 coordinate reverse)");
            state->density_prepare = reinterpret_cast<void*>(density_prepare);
            state->reverse_prepare = reinterpret_cast<void*>(reverse_prepare);
            state->coordinate_reverse = reinterpret_cast<void*>(coordinate_reverse);
            if (state->capabilities
                    & SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2) {
                hipFunction_t prepared_forward = nullptr;
                hipFunction_t prepared_coordinate_reverse = nullptr;
                check_backend(hipModuleGetFunction(
                    &prepared_forward, module,
                    "symmetrix_r0_forward_prepared_v2"),
                    "hipModuleGetFunction(R0 prepared forward)");
                check_backend(hipModuleGetFunction(
                    &prepared_coordinate_reverse, module,
                    "symmetrix_r0_coordinate_reverse_prepared_v2"),
                    "hipModuleGetFunction(R0 prepared coordinate reverse)");
                state->prepared_forward =
                    reinterpret_cast<void*>(prepared_forward);
                state->prepared_coordinate_reverse =
                    reinterpret_cast<void*>(prepared_coordinate_reverse);
            }
        }
        state->forward = reinterpret_cast<void*>(forward);
        if (state->kind == SYMMETRIX_JIT_OPERATOR_KIND_R0_V1)
            warm_r0_residency_cache(*state);
        return OperatorModule(std::move(state), std::move(path));
    } catch (...) {
        hipModuleUnload(module);
        throw;
    }
#elif defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    const bool foundation_stage =
        expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1;
    const bool mh1_stage =
        expectation.kind == SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1;
    if (!foundation_stage && !mh1_stage)
        throw module_error(path,
            "host operator modules support foundation and MH1 stages only");
    std::vector<char> bytes;
    {
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw module_error(path, "stage shared object is unreadable");
        input.seekg(0, std::ios::end);
        const auto end = input.tellg();
        if (end <= 0)
            throw module_error(path, "stage shared object is empty");
        bytes.resize(static_cast<std::size_t>(end));
        input.seekg(0, std::ios::beg);
        input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!input)
            throw module_error(path, "stage shared object is unreadable");
    }
    if (foundation_stage)
        validate_foundation_stage_host_cache(path, bytes, expectation);
    else
        validate_mh1_stage_cache(path, bytes, expectation);
    void* handle = dlopen(path.c_str(), RTLD_NOW|RTLD_LOCAL);
    if (handle == nullptr) {
        const char* error = dlerror();
        throw module_error(
            path, std::string("dlopen failed: ")+(error ? error : "unknown error"));
    }
    try {
        auto state = std::make_unique<OperatorModuleState>();
        state->module = handle;
        state->kind = read_value<std::uint32_t>(
            path, handle, "symmetrix_operator_kind_v1");
        const auto abi = read_value<std::uint32_t>(
            path, handle, "symmetrix_operator_abi_version_v1");
        const auto scalar_kind = read_value<std::uint32_t>(
            path, handle, "symmetrix_operator_scalar_kind_v1");
        const auto scalar_size = read_value<std::uint32_t>(
            path, handle, "symmetrix_operator_scalar_size_v1");
        state->artifact_id = read_text(
            path, handle, "symmetrix_operator_artifact_id_v1");
        state->structure_fingerprint = read_text(
            path, handle, "symmetrix_operator_structure_fingerprint_v1");
        state->target = read_text(path, handle, "symmetrix_operator_target_v1");
        state->metadata = read_text_optional(
            path, handle, "symmetrix_stage_metadata_v1");
        if (!expectation.stage_key.empty() && state->metadata.empty())
            throw module_error(
                path, "source-keyed stage artifact carries no metadata");
        if (mh1_stage) {
            const auto stage_code = read_value<std::uint32_t>(
                path, handle, "symmetrix_operator_stage_code_v1");
            validate_mh1_stage_identity(path, *state, expectation, abi,
                scalar_kind, scalar_size, stage_code);
            validate_mh1_stage_descriptor(path, *state, expectation,
                read_text(path, handle, "symmetrix_mh1_stage_descriptor_v1"),
                read_text(path, handle, "symmetrix_mh1_stage_topology_v1"));
            // Single-entry proof: the one declared entry point must resolve.
            state->mh1_entry = host_symbol(path, handle,
                std::string(expectation.expected_entry_point).c_str());
            // The node-program forward artifact also exports its linear_up
            // interlude; resolve it beside the stage entry so the native
            // binding runs the same binary. Every other family exports none.
            const auto code=static_cast<std::uint32_t>(state->mh1_stage_code);
            const bool node_program=
                mh1_pipeline::mh1_stage_code_kind(code)
                ==SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1;
            // M2.1: layer 0's forward gathers its up rows from the reduced
            // table and exports no interlude; layer 1 still owns one.
            const auto node_program_layer=
                mh1_pipeline::mh1_stage_code_layer(code);
            if(node_program && code%2u==0u && node_program_layer!=0u) {
                const std::string interlude=
                    "symmetrix_mh1_"+std::string(expectation.stage)
                    +"_up_interlude";
                state->mh1_up_interlude_entry=
                    host_symbol(path, handle, interlude.c_str());
            }
            // Task 3: a node-program forward artifact also exports its
            // host-only tiled twin entry. Secondary: absence (a device
            // artifact) leaves the tiled route refused by name in the
            // launcher instead of launching the untiled entry over a tile.
            if(node_program && code%2u==0u) {
                const std::string tile=
                    "symmetrix_mh1_"+std::string(expectation.stage)+"_tile";
                state->mh1_tile_entry=
                    host_symbol_optional(handle, tile.c_str());
            }
            // Task 4: a node-program reverse artifact exports the same
            // host-only tiled twin beside its declared (or factored) entry.
            if(node_program && code%2u==1u) {
                const std::string tile=
                    "symmetrix_mh1_"+std::string(expectation.stage)+"_tile";
                state->mh1_reverse_tile_entry=
                    host_symbol_optional(handle, tile.c_str());
            }
            // Task 5: the h1 reverse artifact also exports the host-only tiled
            // fold entry. The fold is a second entry point over the same
            // artifact, so it is resolved with the reverse artifact, as an
            // optional secondary entry: absence keeps a tiled fold refused by
            // name in the launcher instead of launching the untiled fold over
            // a tile.
            if(node_program && code%2u==1u && (expectation.stage == "h1_reverse" || expectation.stage == "h2_reverse")) {
                const std::string fold_tile=
                    "symmetrix_mh1_"+std::string(expectation.stage)
                    +"_fold_tile";
                state->mh1_fold_tile_entry=
                    host_symbol_optional(handle, fold_tile.c_str());
            }
            // Task 6: a radial reverse artifact exports the host-only
            // receiver-sliced twin beside its declared entry. Secondary:
            // absence (a device artifact) keeps a tiled radial reverse
            // refused by name in the launcher instead of launching the
            // untiled entry over a receiver slice.
            const bool radial=
                mh1_pipeline::mh1_stage_code_kind(code)
                ==SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1;
            if(radial && code%2u==1u) {
                const std::string tile=
                    "symmetrix_mh1_"+std::string(expectation.stage)+"_tile";
                state->mh1_radial_tile_entry=
                    host_symbol_optional(handle, tile.c_str());
            }
            // M4.4 5A/5B: the layer-0 forward and reverse artifacts export
            // their factored r0/h0 entry beside the declared legacy one. It is
            // a secondary entry; absence keeps the explicit factored forward
            // route on its named legacy fallback, while a factored reverse
            // request then refuses instead of mixing the two routes.
            if(node_program_layer==0u
                && (expectation.stage=="r0_forward"
                    || expectation.stage=="h0_forward"
                    || expectation.stage=="r0_reverse"
                    || expectation.stage=="h0_reverse")) {
                const std::string factored=
                    "symmetrix_mh1_"+std::string(expectation.stage);
                state->mh1_factored_entry=
                    host_symbol_optional(handle, factored.c_str());
            }
            return OperatorModule(std::move(state), std::move(path));
        }
        if (state->kind != expectation.kind
            || abi != SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1
            || scalar_kind != expectation.scalar_kind
            || scalar_size != expectation.scalar_size)
            throw module_error(path, "foundation stage ABI identity does not match");
        // The module's declared width drives the launch packet's span
        // checks; the identity comparison above pinned it to the build
        // request.
        state->scalar_size = scalar_size;

        validate_foundation_stage_descriptor(
            path, *state, expectation,
            read_text(path, handle, "symmetrix_foundation_stage_descriptor_v1"),
            read_text(path, handle, "symmetrix_foundation_stage_topology_v1"));
        if (state->threads_per_block <= 0
            || state->threads_per_block > expectation.max_threads_per_block)
            throw module_error(
                path, "foundation stage host launch extents are invalid");
        state->foundation_entry_points.push_back(
            host_symbol(path, handle, "symmetrix_foundation_stage_launch_v1"));
        return OperatorModule(std::move(state), std::move(path));
    } catch (...) {
        dlclose(handle);
        throw;
    }
#else
    (void)path;
    throw std::invalid_argument(
        "Execution operator modules require a CUDA-, HIP-, or host-enabled build.");
#endif
}

OperatorModule::OperatorModule() = default;
OperatorModule::OperatorModule(
    std::unique_ptr<OperatorModuleState> state, std::string path) noexcept
    : state_(std::move(state)), path_(std::move(path))
{}
OperatorModule::~OperatorModule() { reset(); }
OperatorModule::OperatorModule(OperatorModule&& other) noexcept
    : state_(std::move(other.state_)), path_(std::move(other.path_))
{}
OperatorModule& OperatorModule::operator=(OperatorModule&& other) noexcept
{
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
        path_ = std::move(other.path_);
    }
    return *this;
}

void OperatorModule::reset() noexcept
{
    if (state_ != nullptr && state_->mh1_cublas != nullptr)
        state_->mh1_cublas->reset();
    if (state_ != nullptr && state_->module != nullptr) {
#if defined(KOKKOS_ENABLE_CUDA)
        cuModuleUnload(reinterpret_cast<CUmodule>(state_->module));
#elif defined(KOKKOS_ENABLE_HIP)
        hipModuleUnload(reinterpret_cast<hipModule_t>(state_->module));
#elif defined(SYMMETRIX_HOST_OPERATOR_MODULES)
        dlclose(state_->module);
#endif
    }
    state_.reset();
    path_.clear();
}

std::string_view OperatorModule::artifact_id() const noexcept
{
    return state_ == nullptr ? std::string_view() : state_->artifact_id;
}
std::string_view OperatorModule::structure_fingerprint() const noexcept
{
    return state_ == nullptr ? std::string_view() : state_->structure_fingerprint;
}
std::string_view OperatorModule::target() const noexcept
{
    return state_ == nullptr ? std::string_view() : state_->target;
}
std::uint32_t OperatorModule::kind() const noexcept
{
    return state_ == nullptr ? 0u : state_->kind;
}
std::uint32_t OperatorModule::capabilities() const noexcept
{
    return state_ == nullptr ? 0u : state_->capabilities;
}
std::int32_t OperatorModule::threads_per_block() const noexcept
{
    return state_ == nullptr ? 0 : state_->threads_per_block;
}

std::string OperatorModule::foundation_stage_descriptor() const
{
    return state_ == nullptr ? std::string() : state_->foundation_descriptor;
}

std::int32_t OperatorModule::foundation_group_threshold() const noexcept
{
    if (state_ == nullptr || state_->foundation_grid_y
            != OperatorModuleState::FoundationGridY::adaptive_angular)
        return -1;
    return state_->foundation_group_threshold;
}

bool OperatorModule::foundation_group_threshold_from_environment() const noexcept
{
    return state_ != nullptr
        && state_->foundation_group_threshold_source == 1;
}

std::int64_t OperatorModule::foundation_last_launch_nodes() const noexcept
{
    return state_ == nullptr
        ? 0
        : state_->foundation_last_launch_nodes.load(
            std::memory_order_relaxed);
}

std::int64_t OperatorModule::foundation_last_launch_grid_y() const noexcept
{
    return state_ == nullptr
        ? 0
        : state_->foundation_last_launch_grid_y.load(
            std::memory_order_relaxed);
}

std::string OperatorModule::foundation_r1_schedule_report() const
{
    if (!state_ || !state_->r1_schedule.enabled)
        return {};
    const auto& state = *state_;
    const auto& schedule = state.r1_schedule;
    const auto descriptor = nlohmann::json::parse(state.foundation_descriptor);
    const auto rows = state.radial_last_rows.load(std::memory_order_acquire);
    const bool warp = state.r1_last_warp.load(std::memory_order_relaxed);
    const auto source = schedule.warp_min_rows ? "environment"
        : schedule.explicit_choice ? "explicit" : "target";
    nlohmann::json result = {
        {"mode", schedule.autotune ? "autotune"
            : schedule.multiple_entries ? "adaptive" : "static"},
        {"variant", descriptor.at("variant")}, {"target", state.target},
        {"channels", state.threads_per_block}, {"threads", state.threads_per_block},
        {"threshold_source", source}, {"warp_min_rows", nullptr},
        {"selected", nullptr}, {"entry_point", nullptr}, {"reason", "pending"},
        {"rows", nullptr}, {"edges", nullptr}, {"grid", nullptr},
        {"block_launches", state.r1_block_launches.load(std::memory_order_relaxed)},
        {"warp_launches", state.r1_warp_launches.load(std::memory_order_relaxed)}};
    if (schedule.warp_min_rows)
        result["warp_min_rows"] = *schedule.warp_min_rows;
    if (rows >= 0) {
        result["selected"] = warp ? "warp" : "block";
        result["entry_point"] = descriptor.at("entry_points").at(
            state.radial_last_entry.load(std::memory_order_relaxed));
        result["reason"] = schedule.warp_min_rows
            ? (warp ? "rows >= warp_min_rows" : "rows < warp_min_rows") : source;
        result["rows"] = rows;
        result["edges"] = state.radial_last_edges.load(std::memory_order_relaxed);
        result["grid"] = {rows,
            state.foundation_last_launch_grid_y.load(std::memory_order_relaxed),
            state.radial_last_grid_z.load(std::memory_order_relaxed)};
    }
#if defined(KOKKOS_ENABLE_CUDA)
    if (state.radial_tuner) {
        auto tuning = state.radial_tuner->report();
        auto& decision = tuning["result"];
        if (!decision.is_null()) {
            const unsigned winner = decision.at("index").get<unsigned>();
            const auto times = decision.at("median_us");
            const unsigned entries = schedule.entry_count();
            auto& candidates = decision["candidates"];
            for (unsigned i = 0; i < times.size(); ++i) {
                const unsigned entry = i % entries;
                const auto& kernel = schedule.kernels[entry];
                nlohmann::json candidate = {
                    {"entry_point", descriptor.at("entry_points").at(entry)},
                    {"schedule", kernel.warp ? "warp" : "block"},
                    {"staging_edges", kernel.staging_edges(
                        state.foundation_stage == 2, state.threads_per_block)},
                    {"unroll", kernel.unroll}, {"median_us", times[i]},
                    {"angular_groups", i < entries ? 1 : state.foundation_groups}};
                if (state.foundation_group_threshold_source)
                    candidate["angular_groups"] = nullptr;
                candidates.push_back(std::move(candidate));
            }
            decision["configuration"] = candidates.at(winner);
            decision["winner"] = candidates.at(winner).at("schedule");
            // Preserve the original pair of default-kernel measurements.
            decision["median_us"] = {{"block", times[0]}, {"warp", times[1]}};
            decision.erase("index");
        }
        result["threshold_source"] = nullptr;
        if (rows >= 0)
            result["reason"] = decision.is_null() ? "empty_window" :
                tuning.at("status") == "hit" ? "cache_hit" : "measured";
        result["tuning"] = std::move(tuning);
    }
#endif
    return result.dump();
}

std::string OperatorModule::foundation_stage_schedule_report() const
{
    if (!state_ || !state_->r0_stage_schedule.autotune)
        return foundation_r1_schedule_report();
#if defined(KOKKOS_ENABLE_CUDA)
    const auto& state = *state_;
    const auto descriptor = nlohmann::json::parse(state.foundation_descriptor);
    const auto rows = state.radial_last_rows.load(std::memory_order_acquire);
    nlohmann::json result = {
        {"mode", "autotune"}, {"variant", descriptor.at("variant")},
        {"target", state.target}, {"basis_width", state.foundation_declared_basis_width},
        {"threads", state.threads_per_block}, {"selected", nullptr},
        {"entry_point", nullptr}, {"reason", "pending"}, {"rows", nullptr},
        {"edges", nullptr}, {"grid", nullptr},
        {"launches", state.r0_launches.load(std::memory_order_relaxed)}};
    auto tuning = state.radial_tuner->report();
    auto& decision = tuning["result"];
    if (!decision.is_null()) {
        const unsigned winner = decision.at("index").get<unsigned>();
        const auto times = decision.at("median_us");
        auto& candidates = decision["candidates"];
        for (unsigned entry = 0; entry < times.size(); ++entry) {
            const auto& kernel = state.r0_stage_schedule.kernels[entry];
            const auto symbol = descriptor.at("entry_points").at(entry);
            candidates.push_back({
                {"entry_point", symbol}, {"candidate", symbol},
                {"staging_edges", kernel.staging_edges}, {"median_us", times[entry]}});
        }
        decision["configuration"] = candidates.at(winner);
        decision["winner"] = candidates.at(winner).at("entry_point");
    }
    if (rows >= 0) {
        result["entry_point"] = descriptor.at("entry_points").at(
            state.radial_last_entry.load(std::memory_order_relaxed));
        result["selected"] = result["entry_point"];
        result["reason"] = decision.is_null() ? "empty_window" :
            tuning.at("status") == "hit" ? "cache_hit" : "measured";
        result["rows"] = rows;
        result["edges"] = state.radial_last_edges.load(std::memory_order_relaxed);
        result["grid"] = {
            (rows + state.foundation_rows_per_block - 1) / state.foundation_rows_per_block,
            state.foundation_last_launch_grid_y.load(std::memory_order_relaxed),
            state.radial_last_grid_z.load(std::memory_order_relaxed)};
    }
    result["tuning"] = std::move(tuning);
    return result.dump();
#else
    return {};
#endif
}

std::string OperatorModule::mh1_stage_descriptor() const
{
    return state_ == nullptr ? std::string() : state_->mh1_descriptor;
}

std::string OperatorModule::stage_metadata() const
{
    return state_ == nullptr ? std::string() : state_->metadata;
}

void* OperatorModule::mh1_stage_entry() const noexcept
{
    return state_ == nullptr ? nullptr : state_->mh1_entry;
}

std::int32_t OperatorModule::mh1_stage_code() const noexcept
{
    return state_ == nullptr ? -1 : state_->mh1_stage_code;
}

std::int32_t OperatorModule::mh1_radial_threads() const noexcept
{
    return state_ == nullptr || state_->mh1_radial_edge_channels <= 0
        ? 0
        : mh1_pipeline::mh1_pipeline_radial_threads(
            state_->mh1_radial_edge_channels);
}

namespace {

void validate_symmetric_launch(
    const OperatorModuleState* state,
    const SymmetrixJitM0ArgsV1& args,
    const std::int32_t persistent_blocks,
    const std::uint32_t expected_kind)
{
    if (state == nullptr || state->kind != expected_kind)
        throw std::logic_error("Execution symmetric module is unavailable.");
    const bool valid_reserved = expected_kind == SYMMETRIX_JIT_OPERATOR_KIND_M1_V1
        ? (args.reserved
            &~SYMMETRIX_JIT_OPERATOR_M1_ACCUMULATE_INPUT_ADJOINT_V1) == 0
        : args.reserved == 0;
    if (args.struct_size < sizeof(SymmetrixJitM0ArgsV1) || !valid_reserved
        || args.num_nodes < 0 || args.num_nodes > INT32_MAX
        || args.channels <= 0 || args.capture_input_scale_adjoint < 0
        || args.capture_input_scale_adjoint > 1 || persistent_blocks <= 0)
        throw std::invalid_argument("Execution symmetric launch packet is invalid.");
}

SymmetrixJitM0ArgsV2 packed_symmetric_args(
    const SymmetrixJitM0ArgsV1& args, const OperatorModuleState& state)
{
    return {args,
        static_cast<std::int64_t>(state.input_components)*args.channels,
        static_cast<std::int64_t>(state.output_components)*args.channels,
        static_cast<std::int64_t>(state.output_components)*args.channels,
        static_cast<std::int64_t>(state.input_components)*args.channels};
}

void validate_strided_launch(
    const OperatorModuleState& state, const SymmetrixJitM0ArgsV2& args)
{
    if(args.packed.struct_size<sizeof(SymmetrixJitM0ArgsV1)
        ||args.input_node_stride
            <static_cast<std::int64_t>(state.input_components)*args.packed.channels
        ||args.output_node_stride
            <static_cast<std::int64_t>(state.output_components)*args.packed.channels
        ||args.output_adjoint_node_stride
            <static_cast<std::int64_t>(state.output_components)*args.packed.channels
        ||args.input_adjoint_node_stride
            <static_cast<std::int64_t>(state.input_components)*args.packed.channels)
        throw std::invalid_argument("Execution symmetric row strides are invalid.");
}

void validate_symmetric_aliasing(
    const SymmetrixJitM0ArgsV1& args, const bool reverse)
{
    const bool aliases = reverse
        ? args.input_adjoint == args.input : args.output == args.input;
    if(aliases)
        throw std::invalid_argument(
            "Execution symmetric module does not support aliased input/output buffers.");
}

bool validate_symmetric_product_launch(
    const OperatorModuleState* state, const SymmetrixJitM0ArgsV2& strided_args,
    const std::int32_t persistent_blocks, const std::uint32_t kind,
    const bool reverse)
{
    const auto& args = strided_args.packed;
    validate_symmetric_launch(state, args, persistent_blocks, kind);
    if (args.num_nodes == 0)
        return false;
    validate_symmetric_aliasing(args, reverse);
    validate_strided_launch(*state, strided_args);
    validate_owner(*state);
    return true;
}

std::int32_t symmetric_launch_blocks(
    const OperatorModuleState& state, const SymmetrixJitM0ArgsV1& args,
    const bool reverse, const std::int32_t persistent_blocks)
{
    const std::int64_t node_tile = reverse
        ? state.reverse_node_tile : state.forward_node_tile;
    const std::int64_t component_tile = reverse
        ? state.reverse_component_tile : state.forward_component_tile;
    const std::int64_t components = reverse
        ? state.input_components : state.output_components;
    const std::int64_t channel_tiles =
        (static_cast<std::int64_t>(args.channels)+state.channel_tile-1)
        /state.channel_tile;
    const std::int64_t node_tiles = (args.num_nodes+node_tile-1)/node_tile;
    const std::int64_t component_tiles =
        (components+component_tile-1)/component_tile;
    const std::int64_t logical_tiles =
        channel_tiles*node_tiles*component_tiles;
    return detail::launch_blocks(
        logical_tiles, state.logical_tiles_per_block, persistent_blocks);
}

} // namespace

void OperatorModule::validate_m0_launch(
    const SymmetrixJitM0ArgsV1& args, const bool reverse,
    const std::int32_t persistent_blocks) const
{
    if (state_ == nullptr)
        throw std::logic_error("Execution symmetric module is unavailable.");
    (void)validate_symmetric_product_launch(
        state_.get(), packed_symmetric_args(args, *state_), persistent_blocks,
        SYMMETRIX_JIT_OPERATOR_KIND_M0_V1, reverse);
}

void OperatorModule::validate_m1_launch(
    const SymmetrixJitM1ArgsV1& args, const bool reverse,
    const std::int32_t persistent_blocks) const
{
    if (state_ == nullptr)
        throw std::logic_error("Execution symmetric module is unavailable.");
    (void)validate_symmetric_product_launch(
        state_.get(), packed_symmetric_args(args, *state_), persistent_blocks,
        SYMMETRIX_JIT_OPERATOR_KIND_M1_V1, reverse);
}

void OperatorModule::launch_m0_forward(
    const SymmetrixJitM0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    if(state_==nullptr)throw std::logic_error("Execution symmetric module is unavailable.");
    launch_m0_forward_strided(
        packed_symmetric_args(args,*state_),stream,persistent_blocks);
}

void OperatorModule::launch_m0_forward_strided(
    const SymmetrixJitM0ArgsV2& strided_args, void* stream,
    const std::int32_t persistent_blocks) const
{
    const auto& args=strided_args.packed;
    if (!validate_symmetric_product_launch(
            state_.get(), strided_args, persistent_blocks,
            SYMMETRIX_JIT_OPERATOR_KIND_M0_V1, false))
        return;
    const auto blocks = symmetric_launch_blocks(
        *state_, args, false, persistent_blocks);
    void* parameters[] = {const_cast<SymmetrixJitM0ArgsV2*>(&strided_args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(state_->forward), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        "cuLaunchKernel(Execution M0 forward)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state_->forward), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        "hipModuleLaunchKernel(Execution M0 forward)");
#else
    (void)stream;
#endif
}

void OperatorModule::launch_m0_reverse(
    const SymmetrixJitM0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    if(state_==nullptr)throw std::logic_error("Execution symmetric module is unavailable.");
    launch_m0_reverse_strided(
        packed_symmetric_args(args,*state_),stream,persistent_blocks);
}

void OperatorModule::launch_m0_reverse_strided(
    const SymmetrixJitM0ArgsV2& strided_args, void* stream,
    const std::int32_t persistent_blocks) const
{
    const auto& args=strided_args.packed;
    if (!validate_symmetric_product_launch(
            state_.get(), strided_args, persistent_blocks,
            SYMMETRIX_JIT_OPERATOR_KIND_M0_V1, true))
        return;
    const auto blocks = symmetric_launch_blocks(
        *state_, args, true, persistent_blocks);
    void* parameters[] = {const_cast<SymmetrixJitM0ArgsV2*>(&strided_args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(state_->reverse), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        "cuLaunchKernel(Execution M0 reverse)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state_->reverse), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        "hipModuleLaunchKernel(Execution M0 reverse)");
#else
    (void)stream;
#endif
}

void OperatorModule::launch_m1_forward(
    const SymmetrixJitM1ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    if(state_==nullptr)throw std::logic_error("Execution symmetric module is unavailable.");
    launch_m1_forward_strided(
        packed_symmetric_args(args,*state_),stream,persistent_blocks);
}

void OperatorModule::launch_m1_forward_strided(
    const SymmetrixJitM1ArgsV2& strided_args, void* stream,
    const std::int32_t persistent_blocks) const
{
    const auto& args=strided_args.packed;
    if (!validate_symmetric_product_launch(
            state_.get(), strided_args, persistent_blocks,
            SYMMETRIX_JIT_OPERATOR_KIND_M1_V1, false))
        return;
    const auto blocks = symmetric_launch_blocks(
        *state_, args, false, persistent_blocks);
    void* parameters[] = {const_cast<SymmetrixJitM1ArgsV2*>(&strided_args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(state_->forward), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        "cuLaunchKernel(Execution M1 forward)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state_->forward), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        "hipModuleLaunchKernel(Execution M1 forward)");
#else
    (void)stream;
#endif
}

void OperatorModule::launch_m1_reverse(
    const SymmetrixJitM1ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    if(state_==nullptr)throw std::logic_error("Execution symmetric module is unavailable.");
    launch_m1_reverse_strided(
        packed_symmetric_args(args,*state_),stream,persistent_blocks);
}

void OperatorModule::launch_m1_reverse_strided(
    const SymmetrixJitM1ArgsV2& strided_args, void* stream,
    const std::int32_t persistent_blocks) const
{
    const auto& args=strided_args.packed;
    if (!validate_symmetric_product_launch(
            state_.get(), strided_args, persistent_blocks,
            SYMMETRIX_JIT_OPERATOR_KIND_M1_V1, true))
        return;
    const auto blocks = symmetric_launch_blocks(
        *state_, args, true, persistent_blocks);
    void* parameters[] = {const_cast<SymmetrixJitM1ArgsV2*>(&strided_args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(state_->reverse), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        "cuLaunchKernel(Execution M1 reverse)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state_->reverse), blocks, 1, 1,
            state_->threads_per_block, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        "hipModuleLaunchKernel(Execution M1 reverse)");
#else
    (void)stream;
#endif
}

namespace {

void validate_r0_launch(
    const OperatorModuleState* state,
    const SymmetrixJitR0ArgsV1& args,
    const std::int32_t persistent_blocks)
{
    if (state == nullptr || state->kind != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1)
        throw std::logic_error("Execution R0 module is unavailable.");
    if (args.struct_size < sizeof(SymmetrixJitR0ArgsV1)
        || args.radial.struct_size < sizeof(SymmetrixJitR0SplineV1)
        || args.density.struct_size < sizeof(SymmetrixJitR0SplineV1)
        || args.num_nodes < 0 || args.num_nodes > INT32_MAX
        || args.num_edges < 0 || args.num_edges > INT32_MAX
        || args.active_type_count <= 0 || args.channels <= 0
        || args.channels != state->r0_channels
        || args.l_max != state->r0_l_max || args.coordinates_are_unit < 0
        || args.coordinates_are_unit > 1 || args.apply_density_scale < 0
        || args.apply_density_scale > 1
        || args.use_precomputed_scale_adjoint < 0
        || args.use_precomputed_scale_adjoint > 1
        || !std::isfinite(args.cutoff) || args.cutoff <= 0.0
        || persistent_blocks <= 0)
        throw std::invalid_argument("Execution R0 launch packet is invalid.");
}

void launch_r0_kernel(
    const OperatorModuleState& state,
    void* function,
    const SymmetrixJitR0ArgsV1& args,
    void* stream,
    const std::int64_t work_items,
    const std::int32_t owners_per_block,
    const std::int32_t threads_per_block,
    const std::int32_t persistent_blocks,
    const bool persistent,
    const std::uint32_t dynamic_shared_bytes,
    const char* operation)
{
    if (work_items == 0)
        return;
    validate_owner(state);
    static_cast<void>(resident_blocks_per_sm_query(
        state, function, threads_per_block, dynamic_shared_bytes));
    const auto blocks = detail::launch_blocks(
        work_items, owners_per_block,
        persistent ? persistent_blocks : INT32_MAX);
    void* parameters[] = {const_cast<SymmetrixJitR0ArgsV1*>(&args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(function), blocks, 1, 1,
            threads_per_block, 1, 1, dynamic_shared_bytes,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        operation);
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(function), blocks, 1, 1,
            threads_per_block, 1, 1, dynamic_shared_bytes,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        operation);
#else
    (void)function;
    (void)stream;
    (void)dynamic_shared_bytes;
    (void)operation;
#endif
}

} // namespace

void OperatorModule::launch_r0_density_prepare(
    const SymmetrixJitR0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_launch(state_.get(), args, persistent_blocks);
    launch_r0_kernel(
        *state_, state_->density_prepare, args, stream,
        static_cast<std::int64_t>(args.num_nodes)
            *state_->r0_density_extent_multiplier,
        state_->r0_density_owners_per_block,
        state_->r0_density_threads_per_block,
        persistent_blocks, state_->r0_density_persistent != 0,
        0u,
        "Execution R0 density prepare");
}

void OperatorModule::launch_r0_forward(
    const SymmetrixJitR0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_launch(state_.get(), args, persistent_blocks);
    launch_r0_kernel(
        *state_, state_->forward, args, stream,
        static_cast<std::int64_t>(args.num_nodes)
            *state_->r0_forward_extent_multiplier,
        state_->r0_forward_owners_per_block,
        state_->r0_forward_threads_per_block,
        persistent_blocks, state_->r0_forward_persistent != 0,
        0u,
        "Execution R0 forward");
}

void OperatorModule::launch_r0_reverse_prepare(
    const SymmetrixJitR0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_launch(state_.get(), args, persistent_blocks);
    launch_r0_kernel(
        *state_, state_->reverse_prepare, args, stream,
        static_cast<std::int64_t>(args.num_nodes)
            *state_->r0_reverse_prepare_extent_multiplier,
        state_->r0_reverse_prepare_owners_per_block,
        state_->r0_reverse_prepare_threads_per_block,
        persistent_blocks, state_->r0_reverse_prepare_persistent != 0,
        0u,
        "Execution R0 reverse prepare");
}

void OperatorModule::launch_r0_coordinate_reverse(
    const SymmetrixJitR0ArgsV1& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_launch(state_.get(), args, persistent_blocks);
    if (state_->r0_l_max > 3 && args.harmonic_gradients == nullptr)
        throw std::runtime_error(
            "Generated R0 coordinate reverse above l_max=3 requires retained "
            "harmonic gradients.");
    const auto gradient_scratch_bytes = args.harmonic_gradients == nullptr
        ? static_cast<std::uint32_t>(
            state_->r0_coordinate_reverse_owners_per_block*3
            *state_->r0_harmonic_count*state_->scalar_size)
        : 0u;
    launch_r0_kernel(
        *state_, state_->coordinate_reverse, args, stream,
        static_cast<std::int64_t>(args.num_edges)
            *state_->r0_coordinate_reverse_extent_multiplier,
        state_->r0_coordinate_reverse_owners_per_block,
        state_->r0_coordinate_reverse_threads_per_block,
        persistent_blocks, state_->r0_coordinate_reverse_persistent != 0,
        gradient_scratch_bytes,
        "Execution R0 coordinate reverse");
}

namespace {

struct Mh1StageIdentity {
    std::uint32_t kind;
    std::uint32_t layer;
    bool reverse;
};

Mh1StageIdentity mh1_stage_identity(const OperatorModuleState& state)
{
    const auto code = static_cast<std::uint32_t>(state.mh1_stage_code);
    return {mh1_pipeline::mh1_stage_code_kind(code),
        mh1_pipeline::mh1_stage_code_layer(code),
        code%2u != 0u};
}

void require_mh1_stage_binding(const OperatorModuleState* state,
    const std::uint32_t kind, const bool reverse, const char* binding)
{
    if (state == nullptr
        || state->kind != SYMMETRIX_JIT_OPERATOR_KIND_MH1_STAGE_V1
        || state->mh1_entry == nullptr)
        throw std::logic_error("MH1 stage module is unavailable.");
    const auto identity = mh1_stage_identity(*state);
    if (identity.kind != kind || identity.reverse != reverse)
        throw std::logic_error(
            std::string("MH1 stage module launched through the '")+binding
            +"' binding does not embed that stage's packed identity.");
}

void require_mh1_stage_layer(const OperatorModuleState& state,
    const std::uint32_t layer, const char* binding)
{
    if (mh1_stage_identity(state).layer != layer)
        throw std::invalid_argument(
            std::string("MH1 '")+binding+"' launch args address interaction "
            "layer "+std::to_string(layer)+", not the artifact's layer "
            +std::to_string(mh1_stage_identity(state).layer)+".");
}

void require_mh1_count(const std::int64_t value, const char* name,
    const char* binding)
{
    if (value < 0 || value > INT32_MAX)
        throw std::invalid_argument(
            std::string("MH1 '")+binding+"' launch args: '"+name
            +"' is outside [0, INT32_MAX].");
}

void require_mh1_storage(const bool missing, const char* binding)
{
    if (missing)
        throw std::invalid_argument(
            std::string("MH1 '")+binding
            +"' launch args have missing required storage.");
}

// Comparison-based only: the guard negates a finite-magnitude conjunction,
// because a single negated comparison is folded away under
// -ffinite-math-only and would accept NaN.
void require_mh1_spline(const SymmetrixMh1RadialSplineV1& spline,
    const char* binding)
{
    if (spline.struct_size != sizeof(SymmetrixMh1RadialSplineV1)
        || spline.edge_types == 0 || spline.intervals == 0
        || spline.functions == 0 || spline.coefficients == nullptr
        || !symmetrix_guard::positive(spline.h))
        throw std::invalid_argument(
            std::string("MH1 '")+binding+"' launch spline is invalid.");
}

// Generic staged launches are grid-stride over each stage's owner extent.
// Node-program kernels instead own one node per 128-thread block; the typed
// forward/reverse bindings below select that geometry explicitly.
constexpr std::uint32_t mh1_launch_threads = static_cast<std::uint32_t>(
    mh1_pipeline::mh1_pipeline_launch_threads);
#if defined(KOKKOS_ENABLE_HIP)
constexpr std::uint32_t mh1_readout_threads = render::mh1_readout_shared_threads;
#else
constexpr std::uint32_t mh1_readout_threads = render::mh1_readout_threads_per_block;
#endif
constexpr std::int64_t mh1_readout_nodes_per_block =
    render::mh1_readout_nodes_per_block;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
std::uint32_t mh1_launch_blocks(
    const std::int64_t extent, const std::uint32_t threads)
{
    if (extent <= 0)
        return 1;
    return static_cast<std::uint32_t>(
        (extent + static_cast<std::int64_t>(threads) - 1)
        / static_cast<std::int64_t>(threads));
}
#endif

// One staged struct per launch packet. On a host build the artifact exports a
// plain C entry taking the packet by pointer; on a device build the artifact
// exports a `__global__` kernel taking the packet BY VALUE, so the parameter
// array is the address of the packet itself.
template <typename Entry, typename Args>
void dispatch_mh1_launch(const OperatorModuleState& state,
    const Args& args, const std::int64_t extent, const char* binding,
    void* stream, const std::uint32_t threads = mh1_launch_threads,
    const std::int64_t exact_blocks = 0)
{
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    (void)extent;
    (void)stream;
    (void)threads;
    (void)exact_blocks;
    reinterpret_cast<Entry>(state.mh1_entry)(&args);
#elif defined(KOKKOS_ENABLE_CUDA)
    validate_owner(state);
    void* parameters[] = {const_cast<Args*>(&args)};
    const std::uint32_t blocks = exact_blocks > 0
        ? static_cast<std::uint32_t>(exact_blocks)
        : mh1_launch_blocks(extent, threads);
    check_backend(
        cuLaunchKernel(reinterpret_cast<CUfunction>(state.mh1_entry),
            blocks, 1, 1, threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(MH1 ")+binding+")");
#elif defined(KOKKOS_ENABLE_HIP)
    validate_owner(state);
    void* parameters[] = {const_cast<Args*>(&args)};
    const std::uint32_t blocks = exact_blocks > 0
        ? static_cast<std::uint32_t>(exact_blocks)
        : mh1_launch_blocks(extent, threads);
    check_backend(
        hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(state.mh1_entry),
            blocks, 1, 1, threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(MH1 ")+binding+")");
#else
    (void)state;
    (void)args;
    (void)extent;
    (void)stream;
    (void)threads;
    (void)exact_blocks;
    throw std::runtime_error(
        std::string("MH1 '")+binding
        +"' staged launch requires a host, CUDA, or HIP operator-module build.");
#endif
}

template <typename Entry, typename Source, typename Edge>
void dispatch_mh1_launch(const OperatorModuleState& state,
    const Source& source_args, const Edge& edge_args,
    const std::uint32_t blocks, const std::uint32_t threads,
    const char* binding, void* stream)
{
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    (void)blocks;
    (void)threads;
    (void)stream;
    reinterpret_cast<Entry>(state.mh1_entry)(&source_args, &edge_args);
#elif defined(KOKKOS_ENABLE_CUDA)
    validate_owner(state);
    void* parameters[] = {const_cast<Source*>(&source_args),
        const_cast<Edge*>(&edge_args)};
    check_backend(
        cuLaunchKernel(reinterpret_cast<CUfunction>(state.mh1_entry),
            blocks, 1, 1, threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(MH1 ")+binding+")");
#elif defined(KOKKOS_ENABLE_HIP)
    validate_owner(state);
    void* parameters[] = {const_cast<Source*>(&source_args),
        const_cast<Edge*>(&edge_args)};
    check_backend(
        hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(state.mh1_entry),
            blocks, 1, 1, threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(MH1 ")+binding+")");
#else
    (void)state;
    (void)source_args;
    (void)edge_args;
    (void)blocks;
    (void)threads;
    (void)stream;
    throw std::runtime_error(
        std::string("MH1 '")+binding
        +"' staged launch requires a host, CUDA, or HIP operator-module build.");
#endif
}

// M4.4 5A: the factored layer-0 launches use a secondary entry pointer rather
// than the module's declared legacy entry. Host calls the artifact's plain C
// wrapper; device builds launch its kernel with the packet by value.
template <typename Entry, typename Args>
void dispatch_mh1_factored_launch(const OperatorModuleState& state,
    void* entry, const Args& args, const std::int64_t extent,
    const char* binding, void* stream, const std::uint32_t threads,
    const std::int64_t exact_blocks = 0, const std::uint32_t grid_y = 1)
{
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    (void)state;
    (void)extent;
    (void)stream;
    (void)threads;
    (void)exact_blocks;
    (void)grid_y;
    reinterpret_cast<Entry>(entry)(&args);
#elif defined(KOKKOS_ENABLE_CUDA)
    validate_owner(state);
    void* parameters[] = {const_cast<Args*>(&args)};
    const std::uint32_t blocks = exact_blocks > 0
        ? static_cast<std::uint32_t>(exact_blocks)
        : mh1_launch_blocks(extent, threads);
    check_backend(
        cuLaunchKernel(reinterpret_cast<CUfunction>(entry),
            blocks, grid_y, 1, threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(MH1 factored ")+binding+")");
#elif defined(KOKKOS_ENABLE_HIP)
    validate_owner(state);
    void* parameters[] = {const_cast<Args*>(&args)};
    const std::uint32_t blocks = exact_blocks > 0
        ? static_cast<std::uint32_t>(exact_blocks)
        : mh1_launch_blocks(extent, threads);
    check_backend(
        hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(entry),
            blocks, grid_y, 1, threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(MH1 factored ")+binding+")");
#else
    (void)state;
    (void)entry;
    (void)args;
    (void)extent;
    (void)stream;
    (void)threads;
    (void)exact_blocks;
    (void)grid_y;
    throw std::runtime_error(
        std::string("MH1 factored '")+binding
        +"' launch requires a host, CUDA, or HIP operator-module build.");
#endif
}

// The factored radial reverse entry takes the source and edge packets by
// value on a device and by pointer on the host, exactly like the legacy
// radial reverse dispatch, but from the artifact's secondary factored entry.
template <typename Entry, typename Source, typename Edge>
void dispatch_mh1_factored_launch(const OperatorModuleState& state,
    void* entry, const Source& source_args, const Edge& edge_args,
    const std::uint32_t blocks, const char* binding, void* stream,
    const std::uint32_t threads, const std::uint32_t grid_y = 1)
{
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    (void)state;
    (void)blocks;
    (void)stream;
    (void)threads;
    (void)grid_y;
    reinterpret_cast<Entry>(entry)(&source_args, &edge_args);
#elif defined(KOKKOS_ENABLE_CUDA)
    validate_owner(state);
    void* parameters[] = {const_cast<Source*>(&source_args),
        const_cast<Edge*>(&edge_args)};
    check_backend(
        cuLaunchKernel(reinterpret_cast<CUfunction>(entry),
            blocks, grid_y, 1, threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(MH1 factored ")+binding+")");
#elif defined(KOKKOS_ENABLE_HIP)
    validate_owner(state);
    void* parameters[] = {const_cast<Source*>(&source_args),
        const_cast<Edge*>(&edge_args)};
    check_backend(
        hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(entry),
            blocks, grid_y, 1, threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(MH1 factored ")+binding+")");
#else
    (void)state;
    (void)entry;
    (void)source_args;
    (void)edge_args;
    (void)blocks;
    (void)stream;
    (void)threads;
    (void)grid_y;
    throw std::runtime_error(
        std::string("MH1 factored '")+binding
        +"' launch requires a host, CUDA, or HIP operator-module build.");
#endif
}

// Task 7d: one receiver-sliced radial reverse launch. The artifact's
// `<entry>_tile` kernel takes the same two packets by value as the untiled
// entry, so it reuses the explicit-entry two-packet dispatch above with the
// tile packet's own receiver-block count.
template <typename Entry, typename Source, typename Edge>
void dispatch_mh1_radial_tile_launch(const OperatorModuleState& state,
    void* entry, const Source& source_args, const Edge& edge_args,
    const std::uint32_t blocks, void* stream, const std::uint32_t threads)
{
    dispatch_mh1_factored_launch<Entry>(state, entry, source_args, edge_args,
        blocks, "radial reverse tile", stream, threads);
}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// One factored forward phase, mirroring `launch_mh1_phase` over the factored
// family's own entry/cuBLAS vectors.
template <typename Args>
void launch_mh1_factored_phase(OperatorModuleState& state,
    const std::int32_t index, const Args& args, void* stream,
    const char* operation)
{
    const std::int32_t kind = state.mh1_factored_phase_kind[index];
    void* parameters[] = {const_cast<Args*>(&args)};
    if (kind < mh1_phase_kind_cublas) {
        const std::uint32_t blocks = kind == 1
            ? 1024u : static_cast<std::uint32_t>(args.num_nodes);
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state.mh1_factored_phase_entries[index]),
            blocks, 1, 1, static_cast<std::uint32_t>(
                state.mh1_factored_phase_threads[index]), 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            std::string("cuLaunchKernel(")+operation+")");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state.mh1_factored_phase_entries[index]),
            blocks, 1, 1,
            static_cast<std::uint32_t>(
                state.mh1_factored_phase_threads[index]),
            1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            std::string("hipModuleLaunchKernel(")+operation+")");
#endif
        return;
    }
    const auto& phase = state.mh1_factored_cublas_phases[index];
    if (state.mh1_cublas == nullptr || phase.descriptors.empty())
        throw std::logic_error("MH1 factored cuBLAS phase state is incomplete.");
    const auto* bytes = reinterpret_cast<const unsigned char*>(&args);
    std::array<void*, 3> operands {};
    for (std::size_t slot = 0; slot < operands.size(); ++slot)
        std::memcpy(&operands[slot], bytes + phase.bind[slot], sizeof(void*));
    state.mh1_cublas->run(phase.descriptors, kind, phase.name,
        static_cast<const float*>(operands[0]), static_cast<float*>(operands[1]),
        static_cast<const float*>(operands[2]), args.num_nodes, stream);
    if (kind != mh1_phase_kind_cublas_epilogue || args.num_nodes == 0)
        return;
    std::int64_t extent = 0;
    for (const auto& descriptor : phase.descriptors)
        if (descriptor.finalize != 0)
            extent = std::max<std::int64_t>(extent,
                static_cast<std::int64_t>(args.num_nodes)
                    * descriptor.rows_per_node * descriptor.n);
    const std::uint32_t blocks = std::min<std::uint32_t>(
        1024u, mh1_launch_blocks(extent, mh1_node_program_threads));
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(cuLaunchKernel(reinterpret_cast<CUfunction>(phase.epilogue),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(")+operation+" epilogue)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(phase.epilogue),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(")+operation+" epilogue)");
#endif
}
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// One node-program phase: kinds 0/1 launch the artifact kernel (one block per
// node / the GEMM tile grid); kinds 2/3 run the cuBLAS executor on the A, C
// and B pointers the bind table names in the launch struct, and kind 3 then
// launches the bias epilogue on the same stream. The caller holds the module's
// cuBLAS mutex for the whole launch.
template <typename Args>
void launch_mh1_phase(OperatorModuleState& state, const std::int32_t index,
    const Args& args, void* stream, const char* operation)
{
    const std::int32_t kind = state.mh1_phase_kind[index];
    void* parameters[] = {const_cast<Args*>(&args)};
    if (kind < mh1_phase_kind_cublas) {
        const std::uint32_t blocks = kind == 1
            ? 1024u : static_cast<std::uint32_t>(args.num_nodes);
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state.mh1_phase_entries[index]),
            blocks, 1, 1, static_cast<std::uint32_t>(
                state.mh1_phase_threads[index]), 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            std::string("cuLaunchKernel(")+operation+")");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state.mh1_phase_entries[index]),
            blocks, 1, 1,
            static_cast<std::uint32_t>(state.mh1_phase_threads[index]),
            1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            std::string("hipModuleLaunchKernel(")+operation+")");
#endif
        return;
    }
    const auto& phase = state.mh1_cublas_phases[index];
    if (state.mh1_cublas == nullptr || phase.descriptors.empty())
        throw std::logic_error("MH1 cuBLAS phase state is incomplete.");
    const auto* bytes = reinterpret_cast<const unsigned char*>(&args);
    std::array<void*, 3> operands {};
    for (std::size_t slot = 0; slot < operands.size(); ++slot)
        std::memcpy(&operands[slot], bytes + phase.bind[slot], sizeof(void*));
    state.mh1_cublas->run(phase.descriptors, kind, phase.name,
        static_cast<const float*>(operands[0]), static_cast<float*>(operands[1]),
        static_cast<const float*>(operands[2]), args.num_nodes, stream);
    if (kind != mh1_phase_kind_cublas_epilogue || args.num_nodes == 0)
        return;
    std::int64_t extent = 0;
    for (const auto& descriptor : phase.descriptors)
        if (descriptor.finalize != 0)
            extent = std::max<std::int64_t>(extent,
                static_cast<std::int64_t>(args.num_nodes)
                    * descriptor.rows_per_node * descriptor.n);
    const std::uint32_t blocks = std::min<std::uint32_t>(
        1024u, mh1_launch_blocks(extent, mh1_node_program_threads));
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(cuLaunchKernel(reinterpret_cast<CUfunction>(phase.epilogue),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(")+operation+" epilogue)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(phase.epilogue),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(")+operation+" epilogue)");
#endif
}

// One node-program forward tile phase. The tile family mirrors the untiled
// phases index for index: kinds 0/1 launch the tile kernel (one block per tile
// row, or the GEMM fallback's logical-tile grid) and kinds 2/3 run the same
// cuBLAS/rocBLAS descriptors over the tile's row pairs, then the tile
// epilogue. The caller holds the module's cuBLAS mutex.
//
// A GEMM operand is either a resident full-N tensor (the tile's first row and
// the full node count as the prefix stride) or tile scratch (row 0 and the
// tile's row count). The bind table names the A and C fields, and the two
// policy-retained seam tensors switch on their `tile_resident` bit; every
// other field's residency is fixed by the packet contract.
void launch_mh1_forward_tile_phase(OperatorModuleState& state,
    const std::int32_t index,
    const SymmetrixMh1NodeProgramForwardArgsV1& args, void* stream,
    const char* operation)
{
    const std::int32_t kind = state.mh1_tile_phase_kind[index];
    void* parameters[] = {
        const_cast<SymmetrixMh1NodeProgramForwardArgsV1*>(&args)};
    if (kind < mh1_phase_kind_cublas) {
        const std::uint32_t blocks = kind == 1
            ? 1024u : static_cast<std::uint32_t>(args.num_nodes);
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state.mh1_tile_phase_entries[index]),
            blocks, 1, 1, static_cast<std::uint32_t>(
                state.mh1_tile_phase_threads[index]), 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            std::string("cuLaunchKernel(")+operation+")");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state.mh1_tile_phase_entries[index]),
            blocks, 1, 1,
            static_cast<std::uint32_t>(state.mh1_tile_phase_threads[index]),
            1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            std::string("hipModuleLaunchKernel(")+operation+")");
#endif
        return;
    }
    if (index >= state.mh1_phase_count)
        throw std::logic_error(
            "MH1 tiled cuBLAS phase has no untiled descriptor.");
    const auto& phase = state.mh1_cublas_phases[index];
    if (state.mh1_cublas == nullptr || phase.descriptors.empty())
        throw std::logic_error("MH1 tiled cuBLAS phase state is incomplete.");
    const auto* bytes = reinterpret_cast<const unsigned char*>(&args);
    std::array<void*, 3> operands {};
    for (std::size_t slot = 0; slot < operands.size(); ++slot)
        std::memcpy(&operands[slot], bytes + phase.bind[slot], sizeof(void*));
    const std::int64_t rows = args.num_nodes;
    constexpr auto pre_gate_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, pre_gate));
    constexpr auto interaction_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, interaction_output));
    constexpr auto gated_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, gated));
    constexpr auto contracted_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, contracted));
    constexpr auto residual_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, residual_output));
    constexpr auto skip_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramForwardArgsV1, skip_block));
    const auto layout = [&args, rows](const std::int32_t field_offset) {
        const auto resident = std::array<std::int64_t, 2>{
            args.tile_first, args.tile_node_stride};
        const auto tile = std::array<std::int64_t, 2>{0, rows};
        if (field_offset == pre_gate_field)
            return (args.tile_resident & 1u) != 0u ? resident : tile;
        if (field_offset == interaction_field)
            return (args.tile_resident & 2u) != 0u ? resident : tile;
        if (field_offset == gated_field || field_offset == contracted_field
            || field_offset == residual_field || field_offset == skip_field)
            return tile;
        return resident;
    };
    const auto a_layout = layout(phase.bind[0]);
    const auto c_layout = layout(phase.bind[1]);
    state.mh1_cublas->run_tile(phase.descriptors, kind, phase.name,
        static_cast<const float*>(operands[0]), static_cast<float*>(operands[1]),
        static_cast<const float*>(operands[2]), rows,
        a_layout[1], a_layout[0], c_layout[1], c_layout[0], stream);
    if (kind != mh1_phase_kind_cublas_epilogue || rows == 0)
        return;
    std::int64_t extent = 0;
    for (const auto& descriptor : phase.descriptors)
        if (descriptor.finalize != 0)
            extent = std::max<std::int64_t>(extent,
                rows * descriptor.rows_per_node * descriptor.n);
    const std::uint32_t blocks = std::min<std::uint32_t>(
        1024u, mh1_launch_blocks(extent, mh1_node_program_threads));
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(cuLaunchKernel(reinterpret_cast<CUfunction>(
        state.mh1_tile_epilogue_entries[index]),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<CUstream>(stream), parameters, nullptr),
        std::string("cuLaunchKernel(")+operation+" epilogue)");
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(
        state.mh1_tile_epilogue_entries[index]),
        blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
        reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        std::string("hipModuleLaunchKernel(")+operation+" epilogue)");
#endif
}

// One node-program reverse tile phase. The tile family mirrors the untiled
// phases index for index and appends tiled-only node phases (the full-N
// boundary gather). Every reverse GEMM operand is tile scratch: the adjoint
// arenas are addressed at tile row 0 with the tile's node count as the prefix
// stride, while the model-static `prepared_reverse_weights` panel is never
// row-addressed. The caller holds the module's cuBLAS mutex.
void launch_mh1_reverse_tile_phase(OperatorModuleState& state,
    const std::int32_t index,
    const SymmetrixMh1NodeProgramReverseArgsV1& args, void* stream,
    const char* operation)
{
    const std::int32_t kind = state.mh1_tile_phase_kind[index];
    void* parameters[] = {
        const_cast<SymmetrixMh1NodeProgramReverseArgsV1*>(&args)};
    if (kind < mh1_phase_kind_cublas) {
        const std::uint32_t blocks = kind == 1
            ? 1024u : static_cast<std::uint32_t>(args.num_nodes);
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state.mh1_tile_phase_entries[index]),
            blocks, 1, 1, static_cast<std::uint32_t>(
                state.mh1_tile_phase_threads[index]), 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            std::string("cuLaunchKernel(")+operation+")");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state.mh1_tile_phase_entries[index]),
            blocks, 1, 1,
            static_cast<std::uint32_t>(state.mh1_tile_phase_threads[index]),
            1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            std::string("hipModuleLaunchKernel(")+operation+")");
#endif
        return;
    }
    if (index >= state.mh1_phase_count)
        throw std::logic_error(
            "MH1 tiled reverse cuBLAS phase has no untiled descriptor.");
    if (kind != mh1_phase_kind_cublas)
        throw std::logic_error(
            "MH1 tiled reverse phase has an unsupported cuBLAS kind.");
    const auto& phase = state.mh1_cublas_phases[index];
    if (state.mh1_cublas == nullptr || phase.descriptors.empty())
        throw std::logic_error(
            "MH1 tiled reverse cuBLAS phase state is incomplete.");
    const auto* bytes = reinterpret_cast<const unsigned char*>(&args);
    std::array<void*, 3> operands {};
    for (std::size_t slot = 0; slot < operands.size(); ++slot)
        std::memcpy(&operands[slot], bytes + phase.bind[slot], sizeof(void*));
    // The reverse GEMM residency map: every bindable A/C operand is one of
    // the tile scratch adjoints. Anything else would need a row pair this
    // packet does not name, so refuse it rather than read the wrong rows.
    constexpr std::int32_t interaction_adjoint_field =
        static_cast<std::int32_t>(offsetof(
            SymmetrixMh1NodeProgramReverseArgsV1, interaction_adjoint));
    constexpr std::int32_t gated_adjoint_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramReverseArgsV1, gated_adjoint));
    constexpr std::int32_t pre_gate_adjoint_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramReverseArgsV1, pre_gate_adjoint));
    constexpr std::int32_t up_adjoint_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramReverseArgsV1, up_adjoint));
    constexpr std::int32_t message_adjoint_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramReverseArgsV1, message_adjoint));
    constexpr std::int32_t up_input_adjoint_field = static_cast<std::int32_t>(
        offsetof(SymmetrixMh1NodeProgramReverseArgsV1, up_input_adjoint));
    const auto is_tile_adjoint = [](const std::int32_t field) {
        return field == interaction_adjoint_field
            || field == gated_adjoint_field
            || field == pre_gate_adjoint_field
            || field == up_adjoint_field
            || field == message_adjoint_field
            || field == up_input_adjoint_field;
    };
    if (!is_tile_adjoint(phase.bind[0]) || !is_tile_adjoint(phase.bind[1]))
        throw std::logic_error(
            "MH1 tiled reverse phase binds a non-adjoint operand.");
    const std::int64_t rows = args.num_nodes;
    state.mh1_cublas->run_tile(phase.descriptors, kind, phase.name,
        static_cast<const float*>(operands[0]), static_cast<float*>(operands[1]),
        static_cast<const float*>(operands[2]), rows, rows, 0, rows, 0,
        stream);
}

// Task 6e: one fold tile's `linear_up` transpose. The phase is the h1
// reverse tile family's already-resolved GEMM phase, launched through the
// executor's row pair: both the source adjoint and the correction are
// resident full-N tensors, so A and C share the fold's tile pair
// (`tile_first`, `tile_node_stride`) and the prefix stride is the full node
// count (R11), while the model-static reverse panel is never row-addressed.
// The caller holds the module's cuBLAS mutex.
void launch_mh1_fold_tile_gemm(OperatorModuleState& state,
    const std::int32_t index,
    const SymmetrixMh1NodeProgramReverseArgsV1& args, void* stream)
{
    const auto& phase = state.mh1_cublas_phases[index];
    if (state.mh1_cublas == nullptr || phase.descriptors.empty())
        throw std::logic_error("MH1 fold tile GEMM phase state is incomplete.");
    const std::int64_t rows = args.num_nodes;
    state.mh1_cublas->run_tile(phase.descriptors, mh1_phase_kind_cublas,
        phase.name, static_cast<const float*>(args.up_adjoint),
        static_cast<float*>(args.up_input_adjoint),
        static_cast<const float*>(args.prepared_reverse_weights), rows,
        args.tile_node_stride, args.tile_first, args.tile_node_stride,
        args.tile_first, stream);
}

std::unique_lock<std::mutex> lock_mh1_cublas(OperatorModuleState& state)
{
    return (state.mh1_has_cublas_phase
               || state.mh1_has_factored_cublas_phase)
        ? std::unique_lock<std::mutex>(state.mh1_cublas_mutex)
        : std::unique_lock<std::mutex>();
}
#endif

} // namespace

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1RadialForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1,
        false, "radial forward");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.active_type_count == 0)
        throw std::invalid_argument("MH1 radial forward launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "radial forward");
    require_mh1_count(args.num_edges, "num_edges", "radial forward");
    require_mh1_spline(args.radial, "radial forward");
    require_mh1_storage(!args.node_types || !args.num_neigh
        || !args.first_neigh || !args.output_mask || !args.node_density
        || !args.output, "radial forward");
    if (args.num_edges > 0)
        require_mh1_storage(!args.neigh_indices || !args.neigh_types
            || !args.radius || !args.harmonics_values
            || !args.neighbor_features, "radial forward");
    (void)stream;
    const auto threads = static_cast<std::uint32_t>(mh1_radial_threads());
    dispatch_mh1_launch<void (*)(const SymmetrixMh1RadialForwardArgsV1*)>(
        *state_, args, args.num_nodes, "radial forward", stream, threads,
        args.num_nodes > 0 ? args.num_nodes : 1);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1RadialSourceArgsV1& source_args,
    const SymmetrixMh1RadialEdgeArgsV1& edge_args, void* stream,
    const std::int32_t radial_blocks) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1,
        true, "radial reverse");
    if (source_args.struct_size != sizeof(source_args)
        || source_args.reserved != 0 || source_args.reserved2 != 0
        || source_args.active_type_count == 0)
        throw std::invalid_argument("MH1 radial reverse source args are invalid.");
    // Task 6: a tiled packet names an in-range receiver slice of the resident
    // full-N tensors; an untiled packet leaves all four fields zero.
    const bool tiled = source_args.tile_node_stride != 0;
    if (source_args.reserved3 != 0 || source_args.reserved4 != 0
        || source_args.tile_first < 0 || source_args.tile_node_stride < 0
        || (source_args.tile_node_stride == 0
            && source_args.tile_first != 0)
        || (source_args.tile_node_stride != 0
            && source_args.tile_first + source_args.num_nodes
                > source_args.tile_node_stride))
        throw std::invalid_argument(
            "MH1 radial reverse tiled receiver args are invalid.");
    require_mh1_count(source_args.num_nodes, "num_nodes", "radial reverse");
    require_mh1_count(source_args.num_edges, "num_edges", "radial reverse");
    require_mh1_spline(source_args.radial, "radial reverse");
    require_mh1_storage(!source_args.node_types || !source_args.neigh_indices
        || !source_args.neigh_types || !source_args.radius
        || !source_args.output_adjoint || !source_args.output_mask
        || !source_args.node_density_adjoint || !source_args.source_adjoint
        || !source_args.receiver_offsets, "radial reverse");
    if (edge_args.struct_size != sizeof(edge_args) || edge_args.reserved != 0
        || (edge_args.coordinate_scalar_size != sizeof(float)
            && edge_args.coordinate_scalar_size != sizeof(double))
        || edge_args.coordinates_are_unit > 1
        || edge_args.num_nodes != source_args.num_nodes
        || edge_args.num_edges != source_args.num_edges)
        throw std::invalid_argument("MH1 radial reverse edge args are invalid.");
    require_mh1_spline(edge_args.radial, "radial reverse");
    require_mh1_storage(!edge_args.xyz || !edge_args.radius
        || !edge_args.harmonics_values || !edge_args.neighbor_features
        || !edge_args.output_adjoint || !edge_args.directed_forces,
        "radial reverse");
    (void)stream;
    using Entry = void (*)(const SymmetrixMh1RadialSourceArgsV1*,
        const SymmetrixMh1RadialEdgeArgsV1*);
    const std::int32_t blocks = radial_blocks > 0
        ? radial_blocks
        : mh1_pipeline::mh1_pipeline_radial_reverse_blocks(
            source_args.num_nodes);
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    // Task 6: a receiver-sliced packet runs the artifact's tiled twin entry
    // (the untiled entry is untouched, R4/R15). The tile fields were validated
    // above, so the slice is inside the resident full-N tensors.
    if (tiled) {
        if (state_->mh1_radial_tile_entry == nullptr)
            throw std::invalid_argument(
                "MH1 radial reverse artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        reinterpret_cast<Entry>(state_->mh1_radial_tile_entry)(
            &source_args, &edge_args);
        return;
    }
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // Task 7d: a receiver-sliced packet runs the artifact's tiled twin kernel
    // (the untiled entry is untouched, R4/R15). The tile fields were validated
    // above, so the slice is inside the resident full-N tensors. The tile
    // kernel walks only the tile's receivers, so its grid comes from the tile
    // row count rather than the whole-graph schedule.
    if (tiled) {
        if (state_->mh1_radial_tile_entry == nullptr)
            throw std::invalid_argument(
                "MH1 radial reverse artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        const std::uint32_t tile_blocks = static_cast<std::uint32_t>(
            mh1_pipeline::mh1_pipeline_radial_reverse_blocks(
                source_args.num_nodes));
        dispatch_mh1_radial_tile_launch<Entry>(*state_,
            state_->mh1_radial_tile_entry, source_args, edge_args,
            tile_blocks, stream,
            static_cast<std::uint32_t>(mh1_radial_threads()));
        return;
    }
#endif
    dispatch_mh1_launch<Entry>(*state_, source_args, edge_args,
        static_cast<std::uint32_t>(blocks),
        static_cast<std::uint32_t>(mh1_radial_threads()), "radial reverse",
        stream);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1MessageForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_MESSAGE_V1,
        false, "message forward");
    if (args.struct_size != sizeof(args) || args.reserved != 0)
        throw std::invalid_argument("MH1 message forward launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "message forward");
    require_mh1_count(args.num_edges, "num_edges", "message forward");
    require_mh1_storage(!args.num_neigh || !args.first_neigh
        || !args.input_1 || !args.output_mask || !args.output,
        "message forward");
    if (args.num_edges > 0)
        require_mh1_storage(!args.neigh_indices || !args.input_2
            || !args.weights, "message forward");
    (void)stream;
    dispatch_mh1_launch<void (*)(const SymmetrixMh1MessageForwardArgsV1*)>(
        *state_, args, args.num_nodes, "message forward", stream);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1MessageReverseArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_MESSAGE_V1,
        true, "message reverse");
    if (args.struct_size != sizeof(args) || args.reserved != 0)
        throw std::invalid_argument("MH1 message reverse launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "message reverse");
    require_mh1_count(args.num_edges, "num_edges", "message reverse");
    require_mh1_storage(!args.receiver_offsets || !args.input_1
        || !args.output_mask || !args.output_adjoint || !args.source_adjoint,
        "message reverse");
    if (args.num_edges > 0)
        require_mh1_storage(!args.neigh_indices || !args.input_2
            || !args.weights || !args.weight_adjoint
            || !args.harmonics_adjoint, "message reverse");
    (void)stream;
    dispatch_mh1_launch<void (*)(const SymmetrixMh1MessageReverseArgsV1*)>(
        *state_, args, args.num_nodes, "message reverse", stream);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1ConditioningForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_CONDITIONING_V1, false, "conditioning forward");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || (args.flags & ~SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1) != 0
        || args.active_receiver_count > args.num_nodes)
        throw std::invalid_argument(
            "MH1 conditioning forward launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "conditioning forward");
    require_mh1_count(args.num_edges, "num_edges", "conditioning forward");
    require_mh1_storage(!args.source_types || !args.target_indices
        || !args.node_types || !args.receiver_offsets
        || !args.convolution_source_contributions
        || !args.convolution_target_contributions
        || !args.density_source_contributions
        || !args.density_target_contributions || !args.convolution_parameters
        || !args.density_parameters || !args.edge_phi || !args.node_density,
        "conditioning forward");
    if (args.active_receiver_count > 0)
        require_mh1_storage(!args.active_receivers, "conditioning forward");
    if ((args.flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1) != 0)
        require_mh1_storage(!args.edge_cutoff_scale, "conditioning forward");
    (void)stream;
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1ConditioningForwardArgsV1*)>(
        *state_, args,
        args.active_receiver_count > 0 ? args.active_receiver_count
                                      : args.num_nodes,
        "conditioning forward", stream);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1ConditioningReverseArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_CONDITIONING_V1, true, "conditioning reverse");
    if (args.struct_size != sizeof(args)
        || (args.flags & ~SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1) != 0)
        throw std::invalid_argument(
            "MH1 conditioning reverse launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "conditioning reverse");
    require_mh1_count(args.num_edges, "num_edges", "conditioning reverse");
    require_mh1_storage(!args.source_types || !args.target_indices
        || !args.node_types || !args.convolution_source_contributions
        || !args.convolution_target_contributions
        || !args.density_source_contributions
        || !args.density_target_contributions || !args.convolution_parameters
        || !args.density_parameters || !args.edge_phi_adjoint
        || !args.node_density_adjoint || !args.radial_adjoint
        || !args.edge_cutoff_scale_adjoint, "conditioning reverse");
    if ((args.flags & SYMMETRIX_MH1_STAGE_APPLY_EDGE_CUTOFF_V1) != 0)
        require_mh1_storage(!args.edge_cutoff_scale, "conditioning reverse");
    (void)stream;
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1ConditioningReverseArgsV1*)>(
        *state_, args, args.num_edges, "conditioning reverse", stream);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1NodeProgramForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, false,
        "node program forward");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.flags != 0)
        throw std::invalid_argument(
            "MH1 node program forward launch args are invalid.");
    // Tiled rows (Task 3): an untiled launch leaves all three fields zero; a
    // tiled launch names an in-range row span of the resident tensors and only
    // the two seam residency bits.
    if (args.reserved3 != 0 || args.tile_resident > 3u
        || args.tile_first < 0 || args.tile_node_stride < 0
        || (args.tile_node_stride == 0
            && (args.tile_first != 0 || args.tile_resident != 0))
        || (args.tile_node_stride != 0
            && args.tile_first + args.num_nodes > args.tile_node_stride))
        throw std::invalid_argument(
            "MH1 node program forward tiled row args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "node program forward");
    require_mh1_stage_layer(*state_, args.layer, "node program forward");
    require_mh1_storage(!args.layer_input || !args.messages
        || !args.node_density || !args.linear_parameters
        || !args.up || !args.pre_gate
        || !args.interaction_output || !args.layer_output,
        "node program forward");
    // The l-major body writes its gate, skip and folded-correlation slabs
    // through these arenas on both backends.
    require_mh1_storage(!args.gated || !args.skip_block || !args.contracted,
        "node program forward global arenas");
    require_mh1_storage(!args.product_weights,
        "node program forward tree weights");
    if (args.product_num_m <= 0 || args.product_channels <= 0
        || args.product_species <= 0)
        throw std::invalid_argument(
            "MH1 node program forward tree weight shape is invalid.");
    // Layer 1's register-resident gate reads its own residual GEMM row.
    if (args.layer != 0)
        require_mh1_storage(!args.residual_output,
            "node program forward residual row");
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    // Task 3: a packet with a chosen tile grid runs the artifact's tiled twin
    // entry (the untiled entry is untouched, R4). The tile row fields were
    // validated above, so the span `[tile_first, tile_first + num_nodes)` is
    // inside the resident full-N tensors.
    if (args.tile_node_stride != 0) {
        if (state_->mh1_tile_entry == nullptr)
            throw std::invalid_argument(
                "MH1 node program forward artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        reinterpret_cast<void (*)(
            const SymmetrixMh1NodeProgramForwardArgsV1*)>(
                state_->mh1_tile_entry)(&args);
        return;
    }
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1NodeProgramForwardArgsV1*)>(
        *state_, args, args.num_nodes, "node program forward", stream,
        mh1_node_program_threads, args.num_nodes);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (state_->mh1_phase_entries.size() != state_->mh1_phase_kind.size()
        || state_->mh1_phase_entries.size()
            != static_cast<std::size_t>(state_->mh1_phase_count)
        || state_->mh1_phase_threads.size()
            != static_cast<std::size_t>(state_->mh1_phase_count))
        throw std::logic_error("MH1 forward phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    // Task 3d: a packet with a chosen tile grid runs the artifact's tiled
    // phase family (the untiled phases are untouched, R4/R15). The tile row
    // fields were validated above, so the span is inside the resident
    // tensors. A missing family refuses by name rather than launching the
    // untiled phases over a tile.
    if (args.tile_node_stride != 0) {
        if (state_->mh1_tile_phase_count < state_->mh1_phase_count
            || state_->mh1_tile_phase_entries.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count)
            || state_->mh1_tile_phase_kind.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count)
            || state_->mh1_tile_phase_threads.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count))
            throw std::invalid_argument(
                "MH1 node program forward artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        for (std::int32_t index = 0; index < state_->mh1_tile_phase_count;
             ++index)
            launch_mh1_forward_tile_phase(*state_, index, args, stream,
                "MH1 node program forward tile phase");
        return;
    }
    for (std::int32_t index = 0; index < state_->mh1_phase_count; ++index)
        launch_mh1_phase(*state_, index, args, stream,
            "MH1 node program forward phase");
#else
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1NodeProgramForwardArgsV1*)>(
        *state_, args, args.num_nodes, "node program forward", stream,
        mh1_node_program_threads, args.num_nodes);
#endif
}

std::size_t OperatorModule::mh1_reverse_panel_count() const
{
    return static_cast<std::size_t>(state_->mh1_reverse_panel_count);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1NodeProgramReverseArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, true,
        "node program reverse");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.flags != 0)
        throw std::invalid_argument(
            "MH1 node program reverse launch args are invalid.");
    // Tiled rows (Task 4): an untiled launch leaves all of them zero; a tiled
    // launch names an in-range span of the resident tensors and only the two
    // seam residency bits. A retained interaction_output is meaningless
    // without a replayed gated row, so bit 1 requires bit 0 clear (the policy
    // table's masks are 00, 10 and 11).
    if (args.reserved3 != 0 || args.tile_resident > 3u
        || args.tile_first < 0 || args.tile_node_stride < 0
        || (args.tile_node_stride == 0
            && (args.tile_first != 0 || args.tile_resident != 0))
        || (args.tile_node_stride != 0
            && args.tile_first + args.num_nodes > args.tile_node_stride)
        || ((args.tile_resident & 2u) == 0u
            && (args.tile_resident & 1u) != 0u))
        throw std::invalid_argument(
            "MH1 node program reverse tiled row args are invalid.");
    const bool tiled = args.tile_node_stride != 0;
    require_mh1_count(args.num_nodes, "num_nodes", "node program reverse");
    require_mh1_stage_layer(*state_, args.layer, "node program reverse");
    require_mh1_storage(!args.up || !args.messages || !args.node_density
        || !args.layer_output_adjoint || !args.linear_parameters
        || !args.previous_layer_adjoint
        || !args.message_adjoint || !args.up_adjoint || !args.density_adjoint,
        "node program reverse");
    if (!tiled) {
        // An untiled launch consumes the forward-retained seam itself.
        require_mh1_storage(!args.retained_pre_gate
            || !args.retained_interaction_output, "node program reverse");
    } else {
        // A tiled launch binds the resident seam when its bit is set and the
        // replay destination otherwise, and always gathers into full-N.
        require_mh1_storage(
            ((args.tile_resident & 1u) != 0u)
                ? !args.retained_pre_gate : !args.tile_pre_gate,
            "node program reverse seam replay");
        if ((args.tile_resident & 2u) == 0u)
            require_mh1_storage(!args.tile_interaction_output,
                "node program reverse interaction replay");
        if (args.layer != 0 && (args.tile_resident & 1u) == 0u)
            require_mh1_storage(!args.tile_residual_output,
                "node program reverse residual replay");
        if ((args.tile_resident & 1u) == 0u)
            require_mh1_storage(!args.gated,
                "node program reverse gated replay");
        require_mh1_storage(!args.full_message_adjoint
            || !args.full_density_adjoint
            || (args.layer != 0 && !args.full_previous_layer_adjoint),
            "node program reverse full-N gather");
    }
    // The Host reverse body now runs its phases over the whole node range, so
    // it reads and writes the same global adjoint arenas the device body
    // uses; only the block-local tiles and retained, unused path-value arena
    // stay device-only.
    require_mh1_storage(!args.pre_gate_adjoint || !args.gated_adjoint
        || !args.interaction_adjoint || !args.contracted_adjoint
        || (args.layer != 0 && !args.up_input_adjoint),
        "node program reverse adjoint arenas");
    // The reverse product phase rebuilds the forward value tree from the raw
    // weights and selects the species row on both layers.
    require_mh1_storage(!args.product_weights,
        "node program reverse tree weights");
    require_mh1_storage(!args.node_species,
        "node program reverse species rows");
#if !defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    // A tiled packet binds its seam through the residency bits and its
    // scratch through the `tile_*` fields; it never reads the untiled
    // `pre_gate_row`/`interaction_row`/`density_path_values` arenas.
    if (!tiled)
        require_mh1_storage(!args.pre_gate_row || !args.gated
            || !args.interaction_row || !args.density_path_values
            || !args.prepared_reverse_weights,
            "node program reverse global arenas");
#endif
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    // Task 4: a packet with a chosen tile grid runs the artifact's tiled twin
    // entry (the untiled entry is untouched, R4/R15). The tiled row fields
    // were validated above, so the span `[tile_first, tile_first + num_nodes)`
    // is inside the resident full-N tensors.
    if (tiled) {
        if (state_->mh1_reverse_tile_entry == nullptr)
            throw std::invalid_argument(
                "MH1 node program reverse artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        reinterpret_cast<void (*)(
            const SymmetrixMh1NodeProgramReverseArgsV1*)>(
                state_->mh1_reverse_tile_entry)(&args);
        return;
    }
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1NodeProgramReverseArgsV1*)>(
        *state_, args, args.num_nodes, "node program reverse", stream,
        mh1_node_program_threads, args.num_nodes);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // Task 4d: a packet with a chosen tile grid runs the artifact's tiled
    // phase family (the untiled phases are untouched, R4/R15). A missing
    // family refuses by name rather than launching the untiled phases over a
    // tile.
    if (tiled) {
        if (state_->mh1_tile_phase_count < state_->mh1_phase_count
            || state_->mh1_tile_phase_entries.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count)
            || state_->mh1_tile_phase_kind.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count)
            || state_->mh1_tile_phase_threads.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count))
            throw std::invalid_argument(
                "MH1 node program reverse artifact exports no tiled entry; "
                "run the walk untiled or rebuild the stage artifact.");
        validate_owner(*state_);
        const auto tile_lock = lock_mh1_cublas(*state_);
        for (std::int32_t index = 0; index < state_->mh1_tile_phase_count;
             ++index)
            launch_mh1_reverse_tile_phase(*state_, index, args, stream,
                "MH1 node program reverse tile phase");
        return;
    }
    if (state_->mh1_phase_entries.size() != state_->mh1_phase_kind.size()
        || state_->mh1_phase_entries.size()
            != static_cast<std::size_t>(state_->mh1_phase_count)
        || state_->mh1_phase_threads.size()
            != static_cast<std::size_t>(state_->mh1_phase_count))
        throw std::logic_error("MH1 reverse phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    for (std::int32_t index = 0; index < state_->mh1_phase_count; ++index)
        launch_mh1_phase(*state_, index, args, stream,
            "MH1 node program reverse phase");
#else
    dispatch_mh1_launch<
        void (*)(const SymmetrixMh1NodeProgramReverseArgsV1*)>(
        *state_, args, args.num_nodes, "node program reverse", stream,
        mh1_node_program_threads, args.num_nodes);
#endif
}

std::size_t OperatorModule::mh1_fold_phase_count() const
{
    return state_->mh1_fold_phase_indices.size();
}

void OperatorModule::launch_mh1_fold(
    const SymmetrixMh1NodeProgramReverseArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, true, "fold");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.flags != 0 || args.layer == 0)
        throw std::invalid_argument("MH1 fold launch args are invalid.");
    // Task 5's tile contract: the fold names an in-range row span of the
    // resident l-major tensors exactly like the reverse tile packet. The
    // fold's join reads no seam, so the residency bits are meaningless and a
    // tiled fold leaves them zero.
    if (args.reserved3 != 0 || args.tile_resident != 0
        || args.tile_first < 0 || args.tile_node_stride < 0
        || (args.tile_node_stride == 0 && args.tile_first != 0)
        || (args.tile_node_stride != 0
            && args.tile_first + args.num_nodes > args.tile_node_stride))
        throw std::invalid_argument(
            "MH1 fold tiled row args are invalid.");
    const bool tiled = args.tile_node_stride != 0;
    require_mh1_count(args.num_nodes, "num_nodes", "fold");
    require_mh1_stage_layer(*state_, args.layer, "fold");
    // The reverse A-load masks are read from the h1 linear parameter pack.
    require_mh1_storage(!args.up_adjoint || !args.up_input_adjoint
        || !args.prepared_reverse_weights || !args.linear_parameters, "fold");
    if (tiled)
        // The tiled fold's join per tile: the readout seed, layer-1's
        // previous-layer adjoint and the seed layer 0 consumes (all resident
        // full-N, addressed through the tile span above).
        require_mh1_storage(!args.layer_output_adjoint
            || !args.full_previous_layer_adjoint
            || !args.previous_layer_adjoint, "fold join");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (tiled) {
        // Task 6e: one tile runs the h1 reverse tile family's `linear_up`
        // GEMM phases over the fold's resident source adjoint and correction
        // rows, then this artifact's fold join kernel over the same rows.
        // Never fall back to the untiled fold over a tile.
        if (state_->mh1_fold_tile_entry == nullptr)
            throw std::invalid_argument(
                "MH1 fold artifact exports no tiled fold entry; run the walk "
                "untiled or rebuild the reverse artifact.");
        if (state_->mh1_fold_phase_indices.empty()
            || state_->mh1_tile_phase_count < state_->mh1_phase_count
            || state_->mh1_tile_phase_entries.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count)
            || state_->mh1_tile_phase_kind.size()
                != static_cast<std::size_t>(state_->mh1_tile_phase_count))
            throw std::logic_error(
                "MH1 fold tile phase export set is incomplete.");
        for (const std::int32_t index : state_->mh1_fold_phase_indices)
            if (index < 0 || index >= state_->mh1_tile_phase_count
                || index >= state_->mh1_phase_count)
                throw std::logic_error(
                    "MH1 fold tile phase index is out of range.");
        validate_owner(*state_);
        const auto lock = lock_mh1_cublas(*state_);
        const auto kind =
            state_->mh1_tile_phase_kind[state_->mh1_fold_phase_indices.front()];
        for (const std::int32_t index : state_->mh1_fold_phase_indices)
            if (state_->mh1_tile_phase_kind[index] != kind
                || (kind != 1 && kind != mh1_phase_kind_cublas))
                throw std::logic_error("MH1 fold tile GEMM phase kinds disagree.");
        if (kind == mh1_phase_kind_cublas)
            for (const std::int32_t index : state_->mh1_fold_phase_indices)
                launch_mh1_fold_tile_gemm(*state_, index, args, stream);
        // The per-tile join: one block per tile row over the resident
        // readout seed, previous-layer adjoint and correction.
        void* parameters[] = {
            const_cast<SymmetrixMh1NodeProgramReverseArgsV1*>(&args)};
        const std::uint32_t blocks = args.num_nodes > 0
            ? static_cast<std::uint32_t>(args.num_nodes) : 1u;
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state_->mh1_fold_tile_entry),
            blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            "cuLaunchKernel(MH1 fold tile join)");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(state_->mh1_fold_tile_entry),
            blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            "hipModuleLaunchKernel(MH1 fold tile join)");
#endif
        return;
    }
    if (state_->mh1_fold_phase_indices.empty()
        || state_->mh1_phase_entries.size() != state_->mh1_phase_kind.size()
        || state_->mh1_phase_entries.size()
            != static_cast<std::size_t>(state_->mh1_phase_count)
        || state_->mh1_phase_threads.size()
            != static_cast<std::size_t>(state_->mh1_phase_count))
        throw std::logic_error("MH1 fold phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    for (const std::int32_t index : state_->mh1_fold_phase_indices) {
        if (index < 0 || index >= state_->mh1_phase_count
            || (state_->mh1_phase_kind[index] != 1
                && state_->mh1_phase_kind[index] != mh1_phase_kind_cublas)
            || state_->mh1_phase_entries[index] == nullptr)
            throw std::logic_error("MH1 fold phase export set is incomplete.");
        launch_mh1_phase(*state_, index, args, stream,
            "MH1 fold linear_up phase");
    }
#else
    (void)stream;
    if (!tiled)
        throw std::runtime_error(
            "MH1 fold GEMM launch requires a device operator-module build.");
    // Task 5: a tile runs the h1 reverse artifact's host-only fold twin (the
    // transpose and the per-tile join). Never fall back to the untiled fold
    // over a tile.
    if (state_->mh1_fold_tile_entry == nullptr)
        throw std::invalid_argument(
            "MH1 fold artifact exports no tiled fold entry; run the walk "
            "untiled or rebuild the reverse artifact.");
    reinterpret_cast<void (*)(
        const SymmetrixMh1NodeProgramReverseArgsV1*)>(
            state_->mh1_fold_tile_entry)(&args);
#endif
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1ReadoutArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_READOUT_V1,
        false, "readout");
    if (args.struct_size != sizeof(args) || args.flags != 0
        || args.reserved != 0
        || args.layer_count != SYMMETRIX_MH1_PIPELINE_LAYER_COUNT_V1)
        throw std::invalid_argument("MH1 readout launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "readout");
    for (std::uint32_t layer = 0; layer < args.layer_count; ++layer)
        require_mh1_storage(
            !args.layer_output[layer] || !args.readout_parameters[layer]
            || !args.layer_output_adjoint[layer], "readout");
    require_mh1_storage(!args.node_energies, "readout");
    require_mh1_storage(!args.node_species, "readout");
    // Keep a single block for an empty graph.
    const std::int64_t readout_blocks =
        args.num_nodes > 0
        ? (args.num_nodes + mh1_readout_nodes_per_block - 1)
            / mh1_readout_nodes_per_block
        : 1;
    (void)stream;
    dispatch_mh1_launch<void (*)(const SymmetrixMh1ReadoutArgsV1*)>(
        *state_, args, args.num_nodes, "readout", stream, mh1_readout_threads,
        readout_blocks);
}

void OperatorModule::launch_mh1_stage(
    const SymmetrixMh1ReadoutArgsV2& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_READOUT_V1,
        false, "readout");
    if (args.struct_size != sizeof(args) || args.flags != 0
        || args.reserved != 0
        || (args.layer_count != 1 && args.layer_count != 3))
        throw std::invalid_argument("MH1 readout launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "readout");
    for (std::uint32_t layer = 0; layer < args.layer_count; ++layer)
        require_mh1_storage(
            !args.layer_output[layer] || !args.readout_parameters[layer]
            || !args.layer_output_adjoint[layer], "readout");
    require_mh1_storage(!args.node_energies, "readout");
    require_mh1_storage(!args.node_species, "readout");
    // Each V2 worker owns a node, including its nonlinear temporary
    // arrays. Limit block size so the FP64 tail can use a full register file.
    dispatch_mh1_launch<void (*)(const SymmetrixMh1ReadoutArgsV2*)>(
        *state_, args, args.num_nodes, "readout", stream, 128);
}

void OperatorModule::launch_mh1_up_interlude(
    const void* layer_input, const void* linear_parameters,
    const void* h1_bias, const void* node_species, void* up,
    const std::int32_t num_nodes, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, false, "up interlude");
    if (num_nodes < 0 || !layer_input || !linear_parameters || !h1_bias
        || !node_species || !up)
        throw std::invalid_argument(
            "MH1 up interlude launch args are invalid.");
    (void)stream;
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    if (state_->mh1_up_interlude_entry == nullptr)
        throw std::logic_error(
            "MH1 up interlude entry is unavailable in this module.");
    using Entry = void (*)(const void*, const void*, const void*, const void*,
        void*, std::int32_t);
    reinterpret_cast<Entry>(state_->mh1_up_interlude_entry)(
        layer_input, linear_parameters, h1_bias, node_species, up, num_nodes);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const auto count = state_->mh1_up_interlude_count;
    if (count < 2
        || state_->mh1_up_interlude_entries.size() != static_cast<std::size_t>(count)
        || state_->mh1_up_interlude_kind.size() != static_cast<std::size_t>(count))
        throw std::logic_error("MH1 up interlude phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    const void* layer_input_value = layer_input;
    const void* linear_parameters_value = linear_parameters;
    const void* h1_bias_value = h1_bias;
    const void* node_species_value = node_species;
    void* up_value = up;
    std::int32_t num_nodes_value = num_nodes;
    void* parameters[] = {&layer_input_value, &linear_parameters_value,
        &h1_bias_value, &node_species_value, &up_value, &num_nodes_value};
    for (std::int32_t index = 0; index < count; ++index) {
        const std::int32_t kind = state_->mh1_up_interlude_kind[index];
        const auto entry = state_->mh1_up_interlude_entries[index];
        if (entry == nullptr || (kind != 0 && kind != 1
            && kind != mh1_phase_kind_cublas))
            throw std::logic_error("MH1 up interlude phase export set is incomplete.");
        if (kind == mh1_phase_kind_cublas) {
            const auto& phase = state_->mh1_up_interlude_cublas_phases[index];
            if (state_->mh1_cublas == nullptr || phase.descriptors.empty())
                throw std::logic_error("MH1 up interlude cuBLAS state is incomplete.");
            state_->mh1_cublas->run(phase.descriptors, kind, phase.name,
                static_cast<const float*>(layer_input), static_cast<float*>(up),
                static_cast<const float*>(linear_parameters), num_nodes, stream);
            continue;
        }
        const std::uint32_t blocks = kind == 1 ? 1024u
            : static_cast<std::uint32_t>(std::max(1, num_nodes));
#if defined(KOKKOS_ENABLE_CUDA)
        check_backend(cuLaunchKernel(reinterpret_cast<CUfunction>(entry),
            blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
            "cuLaunchKernel(MH1 up interlude phase)");
#elif defined(KOKKOS_ENABLE_HIP)
        check_backend(hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(entry),
            blocks, 1, 1, mh1_node_program_threads, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
            "hipModuleLaunchKernel(MH1 up interlude phase)");
#endif
    }
#else
    (void)layer_input;
    (void)linear_parameters;
    (void)up;
    (void)num_nodes;
    throw std::runtime_error(
        "MH1 up interlude staged launch requires a host, CUDA, or HIP "
        "operator-module build.");
#endif
}

bool OperatorModule::mh1_factored_entry_ready() const noexcept
{
    if (state_ == nullptr || state_->mh1_factored_entry == nullptr)
        return false;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // A device factored h0 body executes as an ordered phase family. The
    // loader refuses a present factored entry with an incomplete family, but
    // route selection must independently never launch a partial family: an
    // entry whose phase set does not cover its declared count is not ready and
    // selects the named legacy fallback. (The radial artifact has no phases,
    // so 0 == 0 holds for it.)
    return state_->mh1_factored_phase_entries.size()
            == static_cast<std::size_t>(state_->mh1_factored_phase_count)
        && state_->mh1_factored_phase_kind.size()
            == state_->mh1_factored_phase_entries.size();
#else
    // A host factored body is the single exported C entry; there is no phase
    // family to complete.
    return true;
#endif
}

void OperatorModule::launch_mh1_factored_stage(
    const SymmetrixMh1RadialForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1,
        false, "factored radial forward");
    if (state_->mh1_factored_entry == nullptr)
        throw std::logic_error(
            "the radial forward artifact exports no factored entry.");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.active_type_count == 0)
        throw std::invalid_argument(
            "MH1 factored radial forward launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes", "factored radial forward");
    require_mh1_count(args.num_edges, "num_edges", "factored radial forward");
    require_mh1_spline(args.radial, "factored radial forward");
    // The factored r0 body writes Phi0 and density only: no neighbor feature,
    // message-index, or output-mask arena exists on this arm.
    require_mh1_storage(!args.node_types || !args.num_neigh
        || !args.first_neigh || !args.node_density || !args.output,
        "factored radial forward");
    // The warp-per-node body reads the pair-type segmentation for its grid.y
    // source-type split, so an absent split is a launch error rather than a
    // silent NULL dereference.
    require_mh1_storage(!args.type_offsets || !args.type_counts
        || !args.type_edges, "factored radial forward type split");
    if (args.num_edges > 0)
        require_mh1_storage(!args.neigh_types || !args.radius
            || !args.harmonics_values, "factored radial forward");
    const auto threads = static_cast<std::uint32_t>(
        mh1_pipeline::mh1_factored_r0_forward_max_threads);
    const std::int64_t warps = threads / 32;
    const std::int64_t blocks = args.num_nodes > 0
        ? (args.num_nodes + warps - 1) / warps : 1;
    dispatch_mh1_factored_launch<
        void (*)(const SymmetrixMh1RadialForwardArgsV1*)>(
        *state_, state_->mh1_factored_entry, args, args.num_nodes,
        "radial forward", stream, threads, blocks, args.active_type_count);
}

void OperatorModule::launch_mh1_factored_stage(
    const SymmetrixMh1NodeProgramForwardArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, false,
        "factored node program forward");
    if (state_->mh1_factored_entry == nullptr)
        throw std::logic_error(
            "the node program forward artifact exports no factored entry.");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.flags != 0 || args.layer != 0)
        throw std::invalid_argument(
            "MH1 factored node program forward launch args are invalid.");
    // The factored h0 body has no tiled row route: it addresses the retained
    // seam full-N and the composition refuses the combination before this
    // launch, so a tiled packet here is a caller error, not a silent untiled
    // run over the wrong rows.
    if (args.tile_first != 0 || args.tile_node_stride != 0
        || args.tile_resident != 0)
        throw std::invalid_argument(
            "MH1 factored node program forward has no tiled row route.");
    require_mh1_count(args.num_nodes, "num_nodes",
        "factored node program forward");
    // The factored h0 body starts at the retained seam: messages are
    // deliberately absent, every other arena the legacy body reads remains
    // required.
    require_mh1_storage(!args.layer_input || !args.node_density
        || !args.linear_parameters || !args.up
        || !args.pre_gate || !args.interaction_output || !args.layer_output,
        "factored node program forward");
    require_mh1_storage(!args.gated || !args.skip_block || !args.contracted
        || !args.node_species || !args.h0_residual,
        "factored node program forward global arenas");
    require_mh1_storage(!args.product_weights,
        "factored node program forward tree weights");
    if (args.messages != nullptr)
        throw std::invalid_argument(
            "MH1 factored node program forward receives no messages.");
    (void)stream;
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    dispatch_mh1_factored_launch<
        void (*)(const SymmetrixMh1NodeProgramForwardArgsV1*)>(
        *state_, state_->mh1_factored_entry, args, args.num_nodes,
        "node program forward", stream, mh1_node_program_threads,
        args.num_nodes);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (state_->mh1_factored_phase_entries.size()
            != state_->mh1_factored_phase_kind.size()
        || state_->mh1_factored_phase_entries.size()
            != static_cast<std::size_t>(state_->mh1_factored_phase_count))
        throw std::logic_error(
            "MH1 factored forward phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    for (std::int32_t index = 0; index < state_->mh1_factored_phase_count;
         ++index)
        launch_mh1_factored_phase(*state_, index, args, stream,
            "MH1 factored node program forward phase");
#else
    dispatch_mh1_factored_launch<
        void (*)(const SymmetrixMh1NodeProgramForwardArgsV1*)>(
        *state_, state_->mh1_factored_entry, args, args.num_nodes,
        "node program forward", stream, mh1_node_program_threads,
        args.num_nodes);
#endif
}

void OperatorModule::launch_mh1_factored_stage(
    const SymmetrixMh1NodeProgramReverseArgsV1& args, void* stream) const
{
    require_mh1_stage_binding(state_.get(),
        SYMMETRIX_MH1_STAGE_KIND_NODE_PROGRAM_V1, true,
        "factored node program reverse");
    if (state_->mh1_factored_entry == nullptr)
        throw std::logic_error(
            "the node program reverse artifact exports no factored entry.");
    if (args.struct_size != sizeof(args) || args.reserved != 0
        || args.flags != 0 || args.layer != 0)
        throw std::invalid_argument(
            "MH1 factored node program reverse launch args are invalid.");
    require_mh1_count(args.num_nodes, "num_nodes",
        "factored node program reverse");
    // The factored h0 reverse starts at the retained seam and emits the
    // retained pre-gate adjoint: it reads no messages and writes no message
    // adjoint, so those arenas are deliberately absent. Every other arena the
    // factored body reads remains required.
    require_mh1_storage(!args.layer_output_adjoint || !args.node_density
        || !args.linear_parameters
        || !args.retained_pre_gate || !args.retained_interaction_output,
        "factored node program reverse");
    require_mh1_storage(!args.interaction_adjoint || !args.gated_adjoint
        || !args.pre_gate_adjoint || !args.density_adjoint
        || !args.node_species || !args.h0_residual,
        "factored node program reverse outputs");
    require_mh1_storage(!args.prepared_reverse_weights,
        "factored node program reverse weights");
    require_mh1_storage(!args.product_weights,
        "factored node program reverse tree weights");
    (void)stream;
#if defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    dispatch_mh1_factored_launch<
        void (*)(const SymmetrixMh1NodeProgramReverseArgsV1*)>(
        *state_, state_->mh1_factored_entry, args, args.num_nodes,
        "node program reverse", stream, mh1_node_program_threads,
        args.num_nodes);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (state_->mh1_factored_phase_entries.size()
            != state_->mh1_factored_phase_kind.size()
        || state_->mh1_factored_phase_entries.size()
            != static_cast<std::size_t>(state_->mh1_factored_phase_count))
        throw std::logic_error(
            "MH1 factored reverse phase export set is incomplete.");
    validate_owner(*state_);
    const auto lock = lock_mh1_cublas(*state_);
    for (std::int32_t index = 0; index < state_->mh1_factored_phase_count;
         ++index)
        launch_mh1_factored_phase(*state_, index, args, stream,
            "MH1 factored node program reverse phase");
#else
    dispatch_mh1_factored_launch<
        void (*)(const SymmetrixMh1NodeProgramReverseArgsV1*)>(
        *state_, state_->mh1_factored_entry, args, args.num_nodes,
        "node program reverse", stream, mh1_node_program_threads,
        args.num_nodes);
#endif
}

void OperatorModule::launch_mh1_factored_stage(
    const SymmetrixMh1RadialSourceArgsV1& source_args,
    const SymmetrixMh1RadialEdgeArgsV1& edge_args, void* stream,
    const std::int32_t radial_blocks) const
{
    require_mh1_stage_binding(state_.get(), SYMMETRIX_MH1_STAGE_KIND_RADIAL_V1,
        true, "factored radial reverse");
    if (state_->mh1_factored_entry == nullptr)
        throw std::logic_error(
            "the radial reverse artifact exports no factored entry.");
    // Task 6 leaves the factored r0 reverse untiled: `pre_gate_adjoint` and
    // `dPhi0` stay full-N on that route, so a tile packet is refused here
    // rather than silently running whole-N.
    if (source_args.tile_node_stride != 0 || source_args.tile_first != 0
        || source_args.reserved3 != 0 || source_args.reserved4 != 0)
        throw std::invalid_argument(
            "MH1 factored radial reverse has no tiled route; run the walk "
            "untiled.");
    if (source_args.struct_size != sizeof(source_args)
        || source_args.reserved != 0 || source_args.reserved2 != 0
        || source_args.active_type_count == 0)
        throw std::invalid_argument(
            "MH1 factored radial reverse source args are invalid.");
    require_mh1_count(source_args.num_nodes, "num_nodes",
        "factored radial reverse");
    require_mh1_count(source_args.num_edges, "num_edges",
        "factored radial reverse");
    require_mh1_spline(source_args.radial, "factored radial reverse");
    // The factored r0 body reads the compact source/target types, geometry,
    // the level-major dPhi0 rows, the density adjoint, the receiver CSR, and
    // the Task 1a pair-type segmentation that keys its grid.y groups. It
    // reads no output mask, no neighbor feature, and writes no layer-0 source
    // adjoint, so those arenas are deliberately absent.
    require_mh1_storage(!source_args.node_types || !source_args.neigh_types
        || !source_args.radius || !source_args.output_adjoint
        || !source_args.node_density_adjoint || !source_args.receiver_offsets
        || !source_args.type_offsets || !source_args.type_edges,
        "factored radial reverse");
    if (edge_args.struct_size != sizeof(edge_args) || edge_args.reserved != 0
        || (edge_args.coordinate_scalar_size != sizeof(float)
            && edge_args.coordinate_scalar_size != sizeof(double))
        || edge_args.coordinates_are_unit > 1
        || edge_args.num_nodes != source_args.num_nodes
        || edge_args.num_edges != source_args.num_edges)
        throw std::invalid_argument(
            "MH1 factored radial reverse edge args are invalid.");
    require_mh1_spline(edge_args.radial, "factored radial reverse");
    require_mh1_storage(!edge_args.xyz || !edge_args.radius
        || !edge_args.harmonics_values || !edge_args.output_adjoint
        || !edge_args.directed_forces, "factored radial reverse");
    (void)stream;
    using Entry = void (*)(const SymmetrixMh1RadialSourceArgsV1*,
        const SymmetrixMh1RadialEdgeArgsV1*);
    const std::int32_t blocks = radial_blocks > 0
        ? radial_blocks
        : mh1_pipeline::mh1_pipeline_radial_reverse_blocks(
            source_args.num_nodes);
    // Upstream `k_Phi0_reverse`'s `2*NB` two-group launch, keyed by source
    // species through `grid.y`. The kernel decodes the same rounded basis.
    const std::int32_t basis_width =
        static_cast<std::int32_t>(source_args.radial.functions) - 1;
    const std::uint32_t group_threads = static_cast<std::uint32_t>(
        mh1_pipeline::mh1_pipeline_radial_threads(basis_width));
    // The emitted body declares `__launch_bounds__(256)`; that is an upper
    // bound for the largest projected basis (128 columns), not the launch
    // width. Fail with the real cause instead of a CUDA invalid-configuration.
    if (2u * group_threads > 256u)
        throw std::invalid_argument(
            "factored radial reverse basis width "
            + std::to_string(basis_width)
            + " exceeds the emitted 256-thread launch bound");
    const std::uint32_t grid_y = static_cast<std::uint32_t>(
        source_args.active_type_count);
    dispatch_mh1_factored_launch<Entry>(*state_, state_->mh1_factored_entry,
        source_args, edge_args, static_cast<std::uint32_t>(blocks),
        "radial reverse", stream, 2u * group_threads, grid_y);
}

namespace {

// Packet validation shared by both foundation launch methods, so the packet
// contract stays in one place. An empty graph (zero nodes) has no storage to
// validate and nothing to launch, so it returns after the header fields.
void validate_foundation_stage_launch(
    const OperatorModuleState& state,
    const SymmetrixFoundationPipelineArgsV1& args)
{
    // The stage's declared topology (captured at load and checked against the
    // build request) is the source of truth for the basis width. Stages whose
    // topology declares a basis width (r0) must match the packet; stages
    // without that key fall back to the packet's own declared width.
    const std::int32_t declared_basis_width =
        state.foundation_declared_basis_width;
    if (args.struct_size != sizeof(args)
        || args.abi_version != SYMMETRIX_FOUNDATION_PIPELINE_ABI_V1
        || args.nodes < 0 || args.nodes > INT32_MAX
        || args.edges < 0 || args.edges > INT32_MAX
        || args.active_types <= 0 || args.types < args.active_types
        || args.basis_width <= 0
        || (declared_basis_width != 0
            && args.basis_width != declared_basis_width)
        || args.r0_intervals <= 0
        || (!state.foundation_single_layer && args.r1_intervals <= 0)
        || !std::isfinite(args.r0_h) || args.r0_h <= 0.0
        || (!state.foundation_single_layer
            && (!std::isfinite(args.r1_h) || args.r1_h <= 0.0))
        || !std::isfinite(args.r0_min)
        || (!state.foundation_single_layer && !std::isfinite(args.r1_min))
        || !std::isfinite(args.cutoff) || args.cutoff <= 0.0
        // The tile window is resolved data: non-negative, inside the
        // graph (rows against nodes, edges against the retained candidate
        // capacity; the packet build already checked the active count and
        // the receiver containment).
        || args.row_begin < 0 || args.row_count < 0
        || args.nodes-args.row_begin < args.row_count
        || args.edge_begin < 0 || args.edge_count < 0
        || args.edges-args.edge_begin < args.edge_count
        // An edge weight pointer needs candidate edges and its node sibling.
        || (args.edge_weights != nullptr
            && (args.edges == 0 || args.node_weights == nullptr)))
        throw std::invalid_argument("Foundation pipeline launch packet is invalid.");
    if (args.scalar_size != state.scalar_size)
        throw std::invalid_argument(
            "Foundation pipeline launch packet scalar_size "
            +std::to_string(args.scalar_size)
            +" does not match the loaded stage module's "
            +std::to_string(state.scalar_size)+".");
    if (args.nodes == 0)
        return;
    if (!state.foundation_single_layer && (!args.row_to_node || !args.node_to_row || !args.node_types
        || !args.type_to_active || !args.receiver_offsets
        || !args.neighbor_offsets
        || !args.inverse_density0 || !args.inverse_density1
        || !args.phi_offsets || !args.phi_paths
        || !args.r1_term_offsets || !args.r1_term_lm1 || !args.r1_term_lm2
        || !args.r1_term_path || !args.r1_term_coefficients
        || !args.r0_basis_coefficients || !args.r1_coefficients
        || !args.m0_weights || !args.m1_weights
        || !args.readout_m0 || !args.readout_m1 || !args.readout_hidden_m0
        || !args.readout_bias || !args.readout_last || !args.atomic_energies
        || !args.phi0 || !args.a0 || !args.m0 || !args.h1
        || !args.phi1 || !args.a1 || !args.m1
        || !args.phi0_adj || !args.a0_adj || !args.m0_adj || !args.h1_adj
        || !args.phi1_adj || !args.a1_adj || !args.m1_adj || !args.m0_scalar_adj
        || !args.density_dot0 || !args.density_dot1 || !args.node_energies
        || (args.readout_linear == nullptr)
        || (args.edges > 0 && (!args.source_rows || !args.neigh_indices
            || !args.pair_types || !args.original_edges
            || !args.geometry || !args.r0_spline_intervals
            || !args.r0_spline_coordinates
            || !args.r1_spline_intervals
            || !args.r1_spline_coordinates || !args.directed_forces)))) {
        std::string missing;
        const auto check = [&] (const char* name, const void* pointer) {
            if (pointer == nullptr)
                missing += std::string(missing.empty() ? "" : ",")+name;
        };
        check("row_to_node", args.row_to_node);
        check("node_to_row", args.node_to_row);
        check("node_types", args.node_types);
        check("type_to_active", args.type_to_active);
        check("receiver_offsets", args.receiver_offsets);
        check("neighbor_offsets", args.neighbor_offsets);
        check("inverse_density0", args.inverse_density0);
        check("inverse_density1", args.inverse_density1);
        check("phi_offsets", args.phi_offsets);
        check("phi_paths", args.phi_paths);
        check("r1_term_offsets", args.r1_term_offsets);
        check("r1_term_lm1", args.r1_term_lm1);
        check("r1_term_lm2", args.r1_term_lm2);
        check("r1_term_path", args.r1_term_path);
        check("r1_term_coefficients", args.r1_term_coefficients);
        check("r0_basis_coefficients", args.r0_basis_coefficients);
        check("r1_coefficients", args.r1_coefficients);
        check("m0_weights", args.m0_weights);
        check("m1_weights", args.m1_weights);
        check("readout_m0", args.readout_m0);
        check("readout_m1", args.readout_m1);
        check("readout_hidden_m0", args.readout_hidden_m0);
        check("readout_linear", args.readout_linear);
        check("readout_bias", args.readout_bias);
        check("readout_last", args.readout_last);
        check("atomic_energies", args.atomic_energies);
        check("phi0", args.phi0);
        check("a0", args.a0);
        check("m0", args.m0);
        check("h1", args.h1);
        check("phi1", args.phi1);
        check("a1", args.a1);
        check("m1", args.m1);
        check("phi0_adj", args.phi0_adj);
        check("a0_adj", args.a0_adj);
        check("m0_adj", args.m0_adj);
        check("h1_adj", args.h1_adj);
        check("phi1_adj", args.phi1_adj);
        check("a1_adj", args.a1_adj);
        check("m1_adj", args.m1_adj);
        check("m0_scalar_adj", args.m0_scalar_adj);
        check("density_dot0", args.density_dot0);
        check("density_dot1", args.density_dot1);
        check("node_energies", args.node_energies);
        check("source_rows", args.source_rows);
        check("neigh_indices", args.neigh_indices);
        check("pair_types", args.pair_types);
        check("original_edges", args.original_edges);
        check("geometry", args.geometry);
        check("r0_spline_intervals", args.r0_spline_intervals);
        check("r0_spline_coordinates", args.r0_spline_coordinates);
        check("r1_spline_intervals", args.r1_spline_intervals);
        check("r1_spline_coordinates", args.r1_spline_coordinates);
        check("directed_forces", args.directed_forces);
        throw std::invalid_argument(
            "Foundation pipeline launch packet has missing storage: "+missing);
    }
    if (state.foundation_single_layer) {
        const std::pair<const char*, const void*> pointers[] = {
            {"row_to_node", args.row_to_node}, {"node_to_row", args.node_to_row},
            {"node_types", args.node_types}, {"type_to_active", args.type_to_active},
            {"receiver_offsets", args.receiver_offsets},
            {"neighbor_offsets", args.neighbor_offsets},
            {"inverse_density0", args.inverse_density0},
            {"inverse_density1", args.inverse_density1},
            {"phi_offsets", args.phi_offsets}, {"phi_paths", args.phi_paths},
            {"r1_term_offsets", args.r1_term_offsets},
            {"r1_term_lm1", args.r1_term_lm1}, {"r1_term_lm2", args.r1_term_lm2},
            {"r1_term_path", args.r1_term_path},
            {"r1_term_coefficients", args.r1_term_coefficients},
            {"r0_basis_coefficients", args.r0_basis_coefficients},
            {"r1_coefficients", args.r1_coefficients},
            {"m0_weights", args.m0_weights}, {"m1_weights", args.m1_weights},
            {"readout_m0", args.readout_m0}, {"readout_m1", args.readout_m1},
            {"readout_hidden_m0", args.readout_hidden_m0},
            {"readout_linear", args.readout_linear},
            {"readout_bias", args.readout_bias}, {"readout_last", args.readout_last},
            {"atomic_energies", args.atomic_energies}, {"phi0", args.phi0},
            {"a0", args.a0}, {"m0", args.m0}, {"h1", args.h1},
            {"phi1", args.phi1}, {"a1", args.a1}, {"m1", args.m1},
            {"phi0_adj", args.phi0_adj}, {"a0_adj", args.a0_adj},
            {"m0_adj", args.m0_adj}, {"h1_adj", args.h1_adj},
            {"phi1_adj", args.phi1_adj}, {"a1_adj", args.a1_adj},
            {"m1_adj", args.m1_adj}, {"m0_scalar_adj", args.m0_scalar_adj},
            {"density_dot0", args.density_dot0},
            {"density_dot1", args.density_dot1},
            {"node_energies", args.node_energies}, {"source_rows", args.source_rows},
            {"neigh_indices", args.neigh_indices}, {"pair_types", args.pair_types},
            {"original_edges", args.original_edges}, {"geometry", args.geometry},
            {"r0_spline_intervals", args.r0_spline_intervals},
            {"r0_spline_coordinates", args.r0_spline_coordinates},
            {"r1_spline_intervals", args.r1_spline_intervals},
            {"r1_spline_coordinates", args.r1_spline_coordinates},
            {"directed_forces", args.directed_forces}};
        static const std::set<std::string> edge_fields = {
            "source_rows", "neigh_indices", "pair_types", "original_edges",
            "geometry", "r0_spline_intervals", "r0_spline_coordinates",
            "r1_spline_intervals", "r1_spline_coordinates", "directed_forces"};
        std::string missing;
        for (const auto& [name, pointer] : pointers) {
            const auto& declaration = state.foundation_access.at(name);
            const bool edge_unused = args.edges == 0 && edge_fields.count(name);
            if (declaration.at("kind").get<std::string>() != "unused"
                && !edge_unused && pointer == nullptr)
                missing += std::string(missing.empty() ? "" : ",") + name;
        }
        if (!missing.empty())
            throw std::invalid_argument(
                "Foundation pipeline launch packet has missing storage: " + missing);
    }
    if (state.foundation_alias
        == OperatorModuleState::FoundationAlias::exact_or_disjoint) {
        // The slab handed to its adjoint spans the stage's declared input
        // components per node: the edge harmonics of a0 in M0 reverse, the
        // hidden harmonics of a1 in M1 reverse.  One fixed 16-row span
        // refused disjoint slabs below the historical edge l_max and, for
        // a1, at every hidden L_max.
        // The slab handed to the stage spans the window's rows: a tiled
        // walk's row slabs are allocated at the tile, so the disjoint span
        // is the resolved row count (the graph's node count under the full
        // window).
        const auto bytes = static_cast<std::uint64_t>(args.row_count)
            *static_cast<std::uint64_t>(state.foundation_input_components)
            *static_cast<std::uint64_t>(state.foundation_channels)
            *static_cast<std::uint64_t>(state.scalar_size);
        const auto validate_alias = [&] (const void* input, const void* adjoint) {
            const auto first = reinterpret_cast<std::uintptr_t>(input);
            const auto second = reinterpret_cast<std::uintptr_t>(adjoint);
            const auto separation = first > second ? first-second : second-first;
            if (first != second && separation < bytes)
                throw std::invalid_argument(
                    "Foundation tree input/adjoint storage must be disjoint or exactly aliased.");
        };
        // The slots are scalar-typed in the ABI and carry no static type
        // here; the loaded module's declared width sizes the span.
        if (state.foundation_adjoint_input_is_a1)
            validate_alias(args.a1, args.a1_adj);
        else
            validate_alias(args.a0, args.a0_adj);
    }
    validate_owner(state);
}

#if defined(KOKKOS_ENABLE_CUDA)
bool validate_radial_trials(const float* storage, std::size_t count,
    std::size_t primary, bool forward)
{
    // The trial stream is synchronized before this scalar reduction.
    using Policy = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
    std::size_t errors = 0;
    Kokkos::parallel_reduce("Radial autotune parity", Policy(0, count),
        KOKKOS_LAMBDA(std::size_t i, std::size_t& failures) {
            const float a = storage[i];
            const float b = storage[count+i];
            const auto u = Kokkos::bit_cast<std::uint32_t>(a);
            const auto v = Kokkos::bit_cast<std::uint32_t>(b);
            constexpr unsigned exponent = 0x7f800000u;
            const float tolerance = i < primary ? 7.0e-6f : 1.0e-5f;
            if ((u & exponent) == exponent || (v & exponent) == exponent
                || (forward ? u != v : Kokkos::abs(a-b) > tolerance))
                ++failures;
        }, errors);
    return errors == 0;
}

// Trial output arenas are private, including any prior-tile or ZBL force
// contributions. The only production launch writes into the live packet.
template<class Launch>
int tune_radial_stage(CudaScheduleTuner& tuner, bool r0, bool forward,
    const SymmetrixFoundationPipelineArgsV1& args,
    OperatorModule::RadialOutputExtents sizes, CUstream stream, Launch launch)
{
    const auto primary = forward ? (r0 ? sizes.phi0 : sizes.phi1)
        : r0 ? std::size_t(0) : sizes.h1_adj;
    const auto forces = forward ? std::size_t(0) : sizes.directed_forces;
    if ((forward && !primary) || (!forward && (!forces || (!r0 && !primary)))
        || primary > SIZE_MAX-forces
        || primary+forces > SIZE_MAX/(2*sizeof(float)))
        throw std::runtime_error("Radial autotune requires valid output extents");
    const auto count = primary + forces;
    Kokkos::View<float*, Kokkos::CudaSpace> scratch(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "Radial autotune outputs"),
        2*count);
    auto* const storage = scratch.data();
    const auto prepare = [&](int index) {
        check_backend(cuMemsetD32Async(
            reinterpret_cast<CUdeviceptr>(storage + index*count), 0, count, stream),
            "cuMemsetD32Async(radial autotune)");
    };
    const auto trial = [&](int index, int slot) {
        auto packet = args;
        float* output = storage + slot*count;
        if (forward) {
            if (r0)
                packet.phi0 = output;
            else
                packet.phi1 = output;
        } else {
            if (!r0)
                packet.h1_adj = output;
            packet.directed_forces = output + primary;
        }
        launch(index, packet);
    };
    const auto validate = [&]() {
        return validate_radial_trials(storage, count, primary, forward);
    };
    return tuner.measure(stream, prepare, trial, validate,
        {{"rows", args.row_count}, {"edges", args.edge_count},
         {"active_types", args.active_types}});
}
#endif

// The shared launch tail: grid shape, stream dispatch, and the entry call.
// A module that declares the source-row index takes the two index pointers
// as kernel arguments after the packet; a plain kernel's signature stops at
// the packet, so the driver never reads the extra parameter slots.
void launch_foundation_stage_entry(
    OperatorModuleState& state,
    const SymmetrixFoundationPipelineArgsV1& args, void* stream,
    const int* source_row_offsets, const int* source_row_edges,
    [[maybe_unused]] OperatorModule::RadialOutputExtents sizes = {})
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // The tile window bounds the launch: one block row set per window row
    // (the body derives its row range from row_begin/row_count), and the
    // adaptive/split decisions see the window's row extent. A full window
    // resolves to the whole-graph decisions unchanged.
    const auto rows = static_cast<std::uint64_t>(args.row_count);
    const auto row_extent = static_cast<std::uint64_t>(
        args.row_begin+args.row_count);
    const auto rows_per_block =
        static_cast<std::uint64_t>(state.foundation_rows_per_block);
    const unsigned grid_x = static_cast<unsigned>(
        (rows+rows_per_block-1)/rows_per_block);
    unsigned grid_y = 1;
    if (state.foundation_grid_y
        == OperatorModuleState::FoundationGridY::active_types)
        grid_y = static_cast<unsigned>(args.active_types);
    else if (state.foundation_grid_y
            == OperatorModuleState::FoundationGridY::adaptive_angular
        && row_extent < static_cast<std::uint64_t>(
            state.foundation_group_threshold))
        grid_y = static_cast<unsigned>(state.foundation_groups);
    const auto receiver_splits = [&](unsigned groups) -> unsigned {
        if (state.foundation_max_receiver_split <= 1)
            return 1;
        const auto denominator = std::max<std::uint64_t>(row_extent*groups, 1);
        const auto occupancy = static_cast<std::uint64_t>(16)
            * static_cast<std::uint64_t>(state.foundation_multiprocessors)
            / denominator;
        return static_cast<unsigned>(std::clamp<std::uint64_t>(
            occupancy, 1, state.foundation_max_receiver_split));
    };
    unsigned grid_z = receiver_splits(grid_y);
    // The last-launch dispatch decision the pipeline report surfaces.
    state.foundation_last_launch_nodes.store(
        static_cast<std::int64_t>(row_extent), std::memory_order_relaxed);
    state.foundation_last_launch_grid_y.store(
        static_cast<std::int64_t>(grid_y), std::memory_order_relaxed);
    // kernelParams entries point AT each argument's value: the packet by
    // value and the two index pointers, so the extra slots must carry the
    // address of the pointer variables, not the device pointers themselves
    // (a device address read on the host faults the launch).
    void* offsets_argument = const_cast<int*>(source_row_offsets);
    void* edges_argument = const_cast<int*>(source_row_edges);
    void* parameters[] = {
        const_cast<SymmetrixFoundationPipelineArgsV1*>(&args),
        &offsets_argument, &edges_argument};
#if defined(KOKKOS_ENABLE_CUDA)
    // Use the actual window length, independent of the tile's row offset.
    const auto& schedule = state.r1_schedule;
    const auto cuda_stream = reinterpret_cast<CUstream>(stream);
    const auto launch = [&](unsigned entry, unsigned groups, unsigned splits,
                            const SymmetrixFoundationPipelineArgsV1& packet) {
        parameters[0] = const_cast<SymmetrixFoundationPipelineArgsV1*>(&packet);
        check_backend(cuLaunchKernel(
            reinterpret_cast<CUfunction>(state.foundation_entry_points[entry]),
            grid_x, groups, splits,
            static_cast<unsigned>(state.threads_per_block), 1, 1,
            static_cast<unsigned>(state.foundation_shared_bytes),
            cuda_stream, parameters, nullptr), "cuLaunchKernel(foundation stage)");
    };
    bool warp = schedule.enabled && schedule.use_warp(args.row_count);
    unsigned entry = schedule.multiple_entries && warp ? 1 : 0;
    if (state.r0_stage_schedule.autotune) {
        int index = state.radial_tuner->winner();
        if (index < 0 && args.edge_count > 0) {
            const auto trial = [&](unsigned i,
                                   const SymmetrixFoundationPipelineArgsV1& packet) {
                launch(i, grid_y, grid_z, packet);
            };
            index = tune_radial_stage(*state.radial_tuner, true,
                state.foundation_stage == 0, args, sizes, cuda_stream, trial);
        }
        if (index >= 0)
            entry = static_cast<unsigned>(index);
    } else if (state.radial_tuner) {
        // A user-specified group threshold keeps the original per-window
        // dispatch. Otherwise compare both complete angular partitions.
        const unsigned entries = schedule.entry_count();
        const auto groups = [&](unsigned index) -> unsigned {
            return index < entries ? grid_y : state.foundation_groups;
        };
        int index = state.radial_tuner->winner();
        if (index < 0 && args.edge_count > 0) {
            const auto trial = [&](unsigned i,
                                   const SymmetrixFoundationPipelineArgsV1& packet) {
                const unsigned y = groups(i);
                launch(i % entries, y, receiver_splits(y), packet);
            };
            index = tune_radial_stage(*state.radial_tuner, false,
                state.foundation_stage == 2, args, sizes, cuda_stream, trial);
        }
        if (index >= 0) {
            entry = static_cast<unsigned>(index) % entries;
            warp = schedule.kernels[entry].warp;
            grid_y = groups(index);
            grid_z = receiver_splits(grid_y);
            state.foundation_last_launch_grid_y.store(grid_y, std::memory_order_relaxed);
        }
    }
    launch(entry, grid_y, grid_z, args);
    if (state.r0_stage_schedule.autotune) {
        state.radial_last_entry.store(entry, std::memory_order_relaxed);
        state.r0_launches.fetch_add(1, std::memory_order_relaxed);
        state.radial_last_edges.store(args.edges, std::memory_order_relaxed);
        state.radial_last_grid_z.store(grid_z, std::memory_order_relaxed);
        state.radial_last_rows.store(args.row_count, std::memory_order_release);
    } else if (schedule.enabled) {
        state.radial_last_entry.store(entry, std::memory_order_relaxed);
        state.r1_last_warp.store(warp, std::memory_order_relaxed);
        auto& launches = warp ? state.r1_warp_launches : state.r1_block_launches;
        launches.fetch_add(1, std::memory_order_relaxed);
        state.radial_last_edges.store(args.edges, std::memory_order_relaxed);
        state.radial_last_grid_z.store(grid_z, std::memory_order_relaxed);
        state.radial_last_rows.store(args.row_count, std::memory_order_release);
    }
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(hipModuleLaunchKernel(
        reinterpret_cast<hipFunction_t>(state.foundation_entry_points.front()),
        grid_x, grid_y, grid_z,
        static_cast<unsigned>(state.threads_per_block), 1, 1,
        static_cast<unsigned>(state.foundation_shared_bytes),
        reinterpret_cast<hipStream_t>(stream),
        parameters, nullptr), "hipModuleLaunchKernel(foundation stage)");
#endif
#elif defined(SYMMETRIX_HOST_OPERATOR_MODULES)
    (void)stream;
    if (state.foundation_source_row_index) {
        using IndexedFoundationStageEntry = void (*)(
            const SymmetrixFoundationPipelineArgsV1*,
            const int*, const int*);
        reinterpret_cast<IndexedFoundationStageEntry>(
            state.foundation_entry_points.front())(
                &args, source_row_offsets, source_row_edges);
    } else {
        using FoundationStageEntry =
            void (*)(const SymmetrixFoundationPipelineArgsV1*);
        reinterpret_cast<FoundationStageEntry>(
            state.foundation_entry_points.front())(&args);
    }
#else
    (void)stream;
    (void)source_row_offsets;
    (void)source_row_edges;
    throw std::runtime_error(
        "Foundation pipeline requires a host, CUDA, or HIP operator-module build.");
#endif
}

} // namespace

void OperatorModule::launch_foundation_stage(
    const SymmetrixFoundationPipelineArgsV1& args, void* stream,
    RadialOutputExtents sizes) const
{
    if (!state_ || state_->kind != SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1
        || state_->foundation_entry_points.size() != state_->radial_entry_count())
        throw std::logic_error("Foundation stage module is unavailable.");
    if (state_->foundation_source_row_index)
        throw std::logic_error(
            "Foundation stage module '"+state_->artifact_id
            +"' declares the source-row index; launch_foundation_stage "
              "cannot serve it.");
    validate_foundation_stage_launch(*state_, args);
    if (args.nodes == 0)
        return;
    launch_foundation_stage_entry(*state_, args, stream, nullptr, nullptr, sizes);
}

void OperatorModule::launch_foundation_stage_with_source_row_index(
    const SymmetrixFoundationPipelineArgsV1& args, void* stream,
    const int* source_row_offsets, const int* source_row_edges) const
{
    if (!state_ || state_->kind != SYMMETRIX_JIT_OPERATOR_KIND_FOUNDATION_STAGE_V1
        || state_->foundation_entry_points.size() != 1)
        throw std::logic_error("Foundation stage module is unavailable.");
    if (!state_->foundation_source_row_index)
        throw std::logic_error(
            "Foundation stage module '"+state_->artifact_id
            +"' does not declare the source-row index; "
              "launch_foundation_stage_with_source_row_index cannot serve "
              "it.");
    validate_foundation_stage_launch(*state_, args);
    if (args.nodes == 0)
        return;
    if (source_row_offsets == nullptr
        || (args.edges > 0 && source_row_edges == nullptr))
        throw std::invalid_argument(
            "Foundation pipeline source-row index storage is missing.");
    launch_foundation_stage_entry(
        *state_, args, stream, source_row_offsets, source_row_edges);
}

bool OperatorModule::foundation_stage_needs_source_row_index()
    const noexcept
{
    return state_ && state_->foundation_source_row_index;
}

namespace {

void validate_r0_prepared_launch(
    const OperatorModuleState* state,
    const SymmetrixJitR0PreparedArgsV2& args,
    const std::int32_t persistent_blocks)
{
    if (state == nullptr || state->kind != SYMMETRIX_JIT_OPERATOR_KIND_R0_V1
        || (state->capabilities & SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2)
            == 0
        || state->prepared_forward == nullptr
        || state->prepared_coordinate_reverse == nullptr)
        throw std::logic_error(
            "Execution R0 prepared-CSR module is unavailable.");
    if (args.struct_size < sizeof(SymmetrixJitR0PreparedArgsV2)
        || args.num_nodes < 0 || args.num_nodes > INT32_MAX
        || args.num_edges < 0 || args.num_edges > INT32_MAX
        || args.active_type_count <= 0 || args.channels <= 0
        || args.l_max < 0 || args.coordinates_are_unit < 0
        || args.coordinates_are_unit > 1 || args.apply_density_scale < 0
        || args.apply_density_scale > 1
        || args.use_precomputed_scale_adjoint < 0
        || args.use_precomputed_scale_adjoint > 1
        || !std::isfinite(args.cutoff) || args.cutoff <= 0.0
        || args.receiver_type_offsets == nullptr
        || (args.num_edges != 0
            && (args.ordered_edges == nullptr
                || args.ordered_pair_ids == nullptr))
        || persistent_blocks <= 0)
        throw std::invalid_argument(
            "Execution prepared R0 launch packet is invalid.");
}

void launch_r0_prepared_kernel(
    const OperatorModuleState& state,
    void* function,
    const SymmetrixJitR0PreparedArgsV2& args,
    void* stream,
    const std::int64_t work_items,
    const std::int32_t persistent_blocks,
    const char* operation)
{
    if (work_items == 0)
        return;
    validate_owner(state);
    const auto blocks = detail::launch_blocks(
        work_items, state.threads_per_block, persistent_blocks);
    void* parameters[] = {const_cast<SymmetrixJitR0PreparedArgsV2*>(&args)};
#if defined(KOKKOS_ENABLE_CUDA)
    check_backend(
        cuLaunchKernel(
            reinterpret_cast<CUfunction>(function), blocks, 1, 1,
            state.threads_per_block, 1, 1, 0,
            reinterpret_cast<CUstream>(stream), parameters, nullptr),
        operation);
#elif defined(KOKKOS_ENABLE_HIP)
    check_backend(
        hipModuleLaunchKernel(
            reinterpret_cast<hipFunction_t>(function), blocks, 1, 1,
            state.threads_per_block, 1, 1, 0,
            reinterpret_cast<hipStream_t>(stream), parameters, nullptr),
        operation);
#else
    (void)function;
    (void)stream;
    (void)operation;
#endif
}

} // namespace

void OperatorModule::launch_r0_prepared_forward(
    const SymmetrixJitR0PreparedArgsV2& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_prepared_launch(state_.get(), args, persistent_blocks);
    const std::int64_t harmonics =
        static_cast<std::int64_t>(args.l_max+1)*(args.l_max+1);
    launch_r0_prepared_kernel(
        *state_, state_->prepared_forward, args, stream,
        args.num_nodes*harmonics*args.channels, persistent_blocks,
        "Execution prepared R0 forward");
}

void OperatorModule::launch_r0_prepared_coordinate_reverse(
    const SymmetrixJitR0PreparedArgsV2& args, void* stream,
    const std::int32_t persistent_blocks) const
{
    validate_r0_prepared_launch(state_.get(), args, persistent_blocks);
    launch_r0_prepared_kernel(
        *state_, state_->prepared_coordinate_reverse, args, stream,
        args.num_edges, persistent_blocks,
        "Execution prepared R0 coordinate reverse");
}

std::int32_t OperatorModule::r0_resident_blocks_per_compute_unit(
    const R0LaunchStage stage, const bool retain_harmonic_gradients) const
{
    if (!state_)
        return 0;
    const auto geometry =
        r0_launch_geometry(*state_, stage, retain_harmonic_gradients);
    return resident_blocks_per_sm_query(
        *state_, geometry.function, geometry.threads_per_block,
        geometry.dynamic_shared_bytes);
}

R0LaunchGridResolution OperatorModule::resolve_r0_launch_grid(
    const R0LaunchStage stage, const std::int64_t base_items,
    const bool retain_harmonic_gradients, const std::int32_t static_blocks,
    const std::int32_t compute_units,
    const std::int32_t calibration_override_blocks_per_sm) const
{
    R0LaunchGridResolution result;
    result.blocks = static_blocks;
    if (!state_) {
        result.rejection_reason = "module unavailable";
        return result;
    }
    const auto geometry =
        r0_launch_geometry(*state_, stage, retain_harmonic_gradients);
    if (geometry.function == nullptr) {
        result.rejection_reason = "stage unavailable";
        return result;
    }
    if (!geometry.persistent) {
        // The launch clamps with INT32_MAX for a non-persistent stage, so a
        // persistent grid here would be reported and then ignored.
        result.selection_source = "not_persistent";
        result.rejection_reason =
            "the stage launches a data-derived grid";
        return result;
    }
    symmetrix::execution::R0GridPolicyRequest request;
    request.work_items = base_items*geometry.extent_multiplier;
    request.owners_per_block = geometry.owners_per_block;
    request.threads_per_block = geometry.threads_per_block;
    request.compute_units = compute_units;
    request.static_blocks = static_blocks;
    request.calibration_override_blocks_per_sm =
        calibration_override_blocks_per_sm;
    if (calibration_override_blocks_per_sm == 0)
        request.resident_blocks_per_sm = resident_blocks_per_sm_query(
            *state_, geometry.function, geometry.threads_per_block,
            geometry.dynamic_shared_bytes);
    const auto policy =
        symmetrix::execution::resolve_r0_grid_policy(request);
    result.blocks = policy.blocks;
    result.resident_blocks_per_compute_unit = policy.resident_blocks_per_sm;
    result.resident_wave_blocks = policy.resident_wave_blocks;
    result.waves = policy.waves;
    result.wave_utilization = policy.wave_utilization;
    result.selection_source = policy.selection_source;
    result.rejection_reason = policy.rejection_reason;
    return result;
}

} // namespace symmetrix::execution
