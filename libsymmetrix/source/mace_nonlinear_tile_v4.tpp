// Memory-bounded spatial-tile streaming (tile-v4) for staged MH1
// (`MACE_Nonlinear`, plan ID `mh1-pipeline-v4-tiled`) and staged `MACE_Polar`
// S/M/L (`polar-pipeline-v4-tiled`).
//
// Adapts the Morton-ordered T-shell halo tiling and barrier-partitioned
// rematerialization strategy of ERStream (Yu, Chen, Zhong, arXiv:2611.37665)
// onto Symmetrix-XL's native Kokkos staged MH1 bundle (T in {1, 2, 3} layers).
//
// Included inside `SYMMETRIX_MACE_NONLINEAR_KOKKOS_PART == 2` of
// `mace_nonlinear_kokkos_impl.tpp`.

#include "foundation_spatial_tiles.hpp"
#include "foundation_spatial_tiles_device.hpp"

#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace symmetrix_mh1_tile_v4_detail {

constexpr std::int64_t kDefaultAutoTileAtoms =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    1024;
#else
    256;
#endif

inline std::size_t checked_add(const std::size_t a, const std::size_t b)
{
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("MH1 tile-v4 byte count overflow.");
    return a + b;
}

inline std::size_t checked_mul(const std::size_t a, const std::size_t b)
{
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("MH1 tile-v4 byte count overflow.");
    return a * b;
}

inline std::size_t grow_capacity(
    const std::size_t current,
    const std::size_t needed,
    const bool strict_budget) noexcept
{
    if (current >= needed)
        return current;
    if (strict_budget || current == 0)
        return needed;
    const std::size_t grown = current + current / 4 + 64;
    return std::max(needed, grown);
}

template <typename T>
void ensure_dev_storage(
    const Kokkos::DefaultExecutionSpace& exec,
    Kokkos::View<T*>& storage,
    const std::size_t needed,
    const bool strict_budget,
    const char* label)
{
    if (needed == 0 || storage.extent(0) >= needed)
        return;
    if (storage.extent(0) > 0)
        exec.fence("MH1 tile-v4 grow device storage");
    const std::size_t cap = grow_capacity(storage.extent(0), needed, strict_budget);
    storage = Kokkos::View<T*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        cap);
}

template <typename T>
void ensure_pinned_storage(
    Kokkos::View<T*, Kokkos::SharedHostPinnedSpace>& pinned,
    const std::size_t needed,
    const bool strict_budget,
    const char* label)
{
    if (needed == 0 || pinned.extent(0) >= needed)
        return;
    const std::size_t cap = grow_capacity(pinned.extent(0), needed, strict_budget);
    pinned = Kokkos::View<T*, Kokkos::SharedHostPinnedSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        cap);
}

template <typename T>
void upload_pinned_to_subview(
    const Kokkos::DefaultExecutionSpace& exec,
    Kokkos::View<T*>& dev_storage,
    Kokkos::View<T*, Kokkos::SharedHostPinnedSpace>& pinned_storage,
    Kokkos::View<T*>& target_view,
    const T* src_data,
    const std::size_t n,
    const bool strict_budget,
    const char* dev_label,
    const char* pin_label)
{
    if (n == 0) {
        target_view = Kokkos::View<T*>();
        return;
    }
    ensure_dev_storage(exec, dev_storage, n, strict_budget, dev_label);
    ensure_pinned_storage(pinned_storage, n, strict_budget, pin_label);
    std::memcpy(pinned_storage.data(), src_data, n * sizeof(T));
    auto dst = Kokkos::subview(dev_storage, Kokkos::make_pair(std::size_t(0), n));
    auto src = Kokkos::subview(pinned_storage, Kokkos::make_pair(std::size_t(0), n));
    Kokkos::deep_copy(exec, dst, src);
    target_view = dst;
}

struct ThreadJoinGuard {
    std::thread& thread;
    ~ThreadJoinGuard() noexcept
    {
        if (thread.joinable())
            thread.join();
    }
};

#if defined(KOKKOS_ENABLE_HIP)
using gpu_event_t = hipEvent_t;
inline void create_event(gpu_event_t& ev)
{
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to create HIP event.");
}
inline void destroy_event(gpu_event_t& ev) noexcept
{
    if (ev != nullptr) {
        (void)hipEventDestroy(ev);
        ev = nullptr;
    }
}
inline void record_event(
    const Kokkos::DefaultExecutionSpace& exec, gpu_event_t ev)
{
    if (hipEventRecord(ev, exec.hip_stream()) != hipSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to record HIP event.");
}
inline void sync_event(gpu_event_t ev)
{
    if (hipEventSynchronize(ev) != hipSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to synchronize HIP event.");
}
#elif defined(KOKKOS_ENABLE_CUDA)
using gpu_event_t = cudaEvent_t;
inline void create_event(gpu_event_t& ev)
{
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to create CUDA event.");
}
inline void destroy_event(gpu_event_t& ev) noexcept
{
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}
inline void record_event(
    const Kokkos::DefaultExecutionSpace& exec, gpu_event_t ev)
{
    if (cudaEventRecord(ev, exec.cuda_stream()) != cudaSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to record CUDA event.");
}
inline void sync_event(gpu_event_t ev)
{
    if (cudaEventSynchronize(ev) != cudaSuccess)
        throw std::runtime_error("MH1 tile-v4 failed to synchronize CUDA event.");
}
#endif

// Build a layer-l masked CSR view on device (zeroing edges for receivers
// r >= layer_active_nodes, sharing all edge arrays with layer 0).
inline void build_masked_layer_csr(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const std::int32_t*> base_active_counts,
    const Kokkos::View<const std::int32_t*> base_receiver_offsets,
    const Kokkos::View<const std::int32_t*> base_type_counts,
    const Kokkos::View<const std::int32_t*> base_type_offsets,
    const Kokkos::View<std::int32_t*> dst_active_counts,
    const Kokkos::View<std::int32_t*> dst_receiver_offsets,
    const Kokkos::View<std::int32_t*> dst_type_counts,
    const Kokkos::View<std::int32_t*> dst_type_offsets,
    const std::size_t num_active,
    const std::size_t layer_active_nodes,
    const std::int32_t layer_edge_count,
    const std::size_t type_stride)
{
    Kokkos::parallel_for(
        "mh1 tile_v4 mask layer csr",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, num_active),
        KOKKOS_LAMBDA(const std::size_t r) {
            const std::size_t base = r * type_stride;
            if (r < layer_active_nodes) {
                dst_active_counts(r) = base_active_counts(r);
                dst_receiver_offsets(r) = base_receiver_offsets(r);
                for (std::size_t s = 0; s < type_stride; ++s) {
                    dst_type_counts(base + s) = base_type_counts(base + s);
                    dst_type_offsets(base + s) = base_type_offsets(base + s);
                }
            } else {
                dst_active_counts(r) = 0;
                dst_receiver_offsets(r) = layer_edge_count;
                for (std::size_t s = 0; s < type_stride; ++s) {
                    dst_type_counts(base + s) = 0;
                    dst_type_offsets(base + s) = layer_edge_count;
                }
            }
            if (r == 0)
                dst_receiver_offsets(num_active) = layer_edge_count;
        });
}

template <typename Scalar>
void zero_halo_readout_adjoints_kernel(
    const Kokkos::DefaultExecutionSpace& exec,
    Scalar* adj,
    const Kokkos::View<const int*> prefix,
    const Kokkos::View<const int*> within,
    const Kokkos::View<const int*> band,
    const std::size_t num_active,
    const std::size_t num_owned,
    const std::size_t width)
{
    if (num_active <= num_owned || width == 0)
        return;
    const std::size_t halo_nodes = num_active - num_owned;
    Kokkos::parallel_for(
        "mh1 tile_v4 zero halo readout adjoint",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, halo_nodes * width),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const std::size_t node = num_owned + flat / width;
            const std::size_t c = flat % width;
            adj[num_active * static_cast<std::size_t>(prefix(c))
                + node * static_cast<std::size_t>(band(c))
                + static_cast<std::size_t>(within(c))] = Scalar(0);
        });
}

inline void scatter_owned_energies_kernel(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const double*> tile_energies,
    const Kokkos::View<const int*> tile_local_to_global,
    const Kokkos::View<double*> global_energies,
    const std::size_t num_owned)
{
    if (num_owned == 0)
        return;
    Kokkos::parallel_for(
        "mh1 tile_v4 scatter owned energies",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, num_owned),
        KOKKOS_LAMBDA(const std::size_t i) {
            global_energies(tile_local_to_global(i)) = tile_energies(i);
        });
}

template <typename Scalar>
void scatter_owned_features_kernel(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const Scalar**, Kokkos::LayoutRight> tile_features,
    const Kokkos::View<const int*> tile_local_to_global,
    const Kokkos::View<Scalar**, Kokkos::LayoutRight> global_features,
    const std::size_t num_owned,
    const std::size_t width)
{
    if (num_owned == 0 || width == 0)
        return;
    Kokkos::parallel_for(
        "mh1 tile_v4 scatter owned features",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, num_owned * width),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const std::size_t i = flat / width;
            const std::size_t c = flat % width;
            global_features(tile_local_to_global(i), c) = tile_features(i, c);
        });
}

template <typename Scalar>
void gather_owned_seed_kernel(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const Scalar**, Kokkos::LayoutRight> global_seed,
    const Kokkos::View<const int*> tile_local_to_global,
    const Kokkos::View<Scalar**, Kokkos::LayoutRight> tile_seed,
    const std::size_t num_owned,
    const std::size_t num_active,
    const std::size_t width)
{
    if (num_active == 0 || width == 0)
        return;
    Kokkos::parallel_for(
        "mh1 tile_v4 gather owned seed",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, num_active * width),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const std::size_t i = flat / width;
            const std::size_t c = flat % width;
            tile_seed(i, c) = (i < num_owned)
                ? global_seed(tile_local_to_global(i), c)
                : Scalar(0);
        });
}

template <typename Scalar>
void fold_tile_forces_and_stress_kernel(
    const Kokkos::DefaultExecutionSpace& exec,
    const Kokkos::View<const double*> directed_forces,
    const Kokkos::View<const std::int32_t*> sources,
    const Kokkos::View<const std::int32_t*> receiver_offsets,
    const Kokkos::View<const double*> radius,
    const Kokkos::View<const Scalar*> unit_xyz,
    const Kokkos::View<const int*> local_to_global,
    const Kokkos::View<double*> global_forces,
    const Kokkos::View<double*> global_stress,
    const std::size_t num_active,
    const bool accumulate_forces,
    const bool accumulate_stress,
    const double stress_scale)
{
    if (num_active == 0 || (!accumulate_forces && !accumulate_stress))
        return;
    Kokkos::parallel_for(
        "mh1 tile_v4 fold forces and stress",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(exec, 0, num_active),
        KOKKOS_LAMBDA(const std::size_t receiver) {
            const std::size_t begin =
                static_cast<std::size_t>(receiver_offsets(receiver));
            const std::size_t end =
                static_cast<std::size_t>(receiver_offsets(receiver + 1));
            if (begin >= end)
                return;
            double local_f[3] = {0.0, 0.0, 0.0};
            double local_v[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (std::size_t edge = begin; edge < end; ++edge) {
                const double f0 = directed_forces(3 * edge);
                const double f1 = directed_forces(3 * edge + 1);
                const double f2 = directed_forces(3 * edge + 2);
                if (accumulate_forces) {
                    const std::size_t g_src = static_cast<std::size_t>(
                        local_to_global(sources(edge)));
                    Kokkos::atomic_add(&global_forces(3 * g_src), f0);
                    Kokkos::atomic_add(&global_forces(3 * g_src + 1), f1);
                    Kokkos::atomic_add(&global_forces(3 * g_src + 2), f2);
                    local_f[0] += f0;
                    local_f[1] += f1;
                    local_f[2] += f2;
                }
                if (accumulate_stress) {
                    const double r = radius(edge);
                    const Scalar sf0 = static_cast<Scalar>(f0);
                    const Scalar sf1 = static_cast<Scalar>(f1);
                    const Scalar sf2 = static_cast<Scalar>(f2);
                    const Scalar v0 = static_cast<Scalar>(
                        r * static_cast<double>(unit_xyz(3 * edge)));
                    const Scalar v1 = static_cast<Scalar>(
                        r * static_cast<double>(unit_xyz(3 * edge + 1)));
                    const Scalar v2 = static_cast<Scalar>(
                        r * static_cast<double>(unit_xyz(3 * edge + 2)));
                    local_v[0] += static_cast<double>(sf0 * v0);
                    local_v[1] += static_cast<double>(sf0 * v1);
                    local_v[2] += static_cast<double>(sf0 * v2);
                    local_v[3] += static_cast<double>(sf1 * v0);
                    local_v[4] += static_cast<double>(sf1 * v1);
                    local_v[5] += static_cast<double>(sf1 * v2);
                    local_v[6] += static_cast<double>(sf2 * v0);
                    local_v[7] += static_cast<double>(sf2 * v1);
                    local_v[8] += static_cast<double>(sf2 * v2);
                }
            }
            if (accumulate_forces) {
                const std::size_t g_rec =
                    static_cast<std::size_t>(local_to_global(receiver));
                Kokkos::atomic_add(&global_forces(3 * g_rec), -local_f[0]);
                Kokkos::atomic_add(&global_forces(3 * g_rec + 1), -local_f[1]);
                Kokkos::atomic_add(&global_forces(3 * g_rec + 2), -local_f[2]);
            }
            if (accumulate_stress) {
                for (int comp = 0; comp < 9; ++comp)
                    Kokkos::atomic_add(
                        &global_stress(comp), stress_scale * local_v[comp]);
            }
        });
}

} // namespace symmetrix_mh1_tile_v4_detail

template <typename Precision>
struct MaceBackboneKokkosT<Precision>::Mh1TileV4RuntimeState {
    symmetrix::spatial_tiles::SpatialCellList cell_list;
    symmetrix::spatial_tiles::SpatialTilePartition partition;
    std::array<symmetrix::spatial_tiles::SpatialTileBuilderScratch, 2> tile_scratch;
    std::array<symmetrix::spatial_tiles::SpatialTileGraph, 2> tile_buf;

    // Pinned host staging (2 slots for double-buffered GPU overlap).
    std::array<Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>, 2> pin_feature_types;
    std::array<Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>, 2> pin_num_neigh;
    std::array<Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>, 2> pin_neigh_indices;
    std::array<Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>, 2> pin_neigh_types;
    std::array<Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>, 2> pin_xyz;
    std::array<Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>, 2> pin_radii;
    std::array<Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>, 2> pin_local_to_global;

    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_global_types;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_energies;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_forces;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_stress;

    // Persistent high-water device buffers.
    symmetrix::spatial_tiles::KokkosSpatialTileSearch device_search;
    Kokkos::View<int*> dev_global_types;
    Kokkos::View<int*> dev_feature_types;
    Kokkos::View<int*> dev_num_neigh;
    Kokkos::View<int*> dev_neigh_indices;
    Kokkos::View<int*> dev_neigh_types;
    Kokkos::View<double*> dev_xyz;
    Kokkos::View<double*> dev_radii;
    Kokkos::View<int*> dev_local_to_global;

    // Per-layer masked CSR device views (slots 1 and 2 for 2L/3L models).
    std::array<Kokkos::View<std::int32_t*>, 3> layer_active_counts;
    std::array<Kokkos::View<std::int32_t*>, 3> layer_receiver_offsets;
    std::array<Kokkos::View<std::int32_t*>, 3> layer_type_counts;
    std::array<Kokkos::View<std::int32_t*>, 3> layer_type_offsets;

    // System-sized output accumulators.
    Kokkos::View<double*> global_node_energies_storage;
    Kokkos::View<double*> global_atom_forces_storage;
    Kokkos::View<double*> global_stress_storage;

    // Polar barrier-partitioned global retained features & per-tile seed.
    std::vector<Kokkos::View<Precision**, Kokkos::LayoutRight>>
        polar_global_features;
    Kokkos::View<Precision**, Kokkos::LayoutRight> polar_tile_seed_storage;

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    std::array<symmetrix_mh1_tile_v4_detail::gpu_event_t, 2> slot_events{
        nullptr, nullptr};
    std::array<bool, 2> slot_event_pending{false, false};

    void ensure_events()
    {
        for (auto& ev : slot_events)
            if (ev == nullptr)
                symmetrix_mh1_tile_v4_detail::create_event(ev);
    }
    void wait_slot(const std::size_t slot)
    {
        if (slot_event_pending[slot] && slot_events[slot] != nullptr) {
            symmetrix_mh1_tile_v4_detail::sync_event(slot_events[slot]);
            slot_event_pending[slot] = false;
        }
    }
    void mark_slot(
        const Kokkos::DefaultExecutionSpace& exec, const std::size_t slot)
    {
        ensure_events();
        symmetrix_mh1_tile_v4_detail::record_event(exec, slot_events[slot]);
        slot_event_pending[slot] = true;
    }
    void wait_all_slots() noexcept
    {
        for (std::size_t slot = 0; slot < 2; ++slot) {
            if (slot_event_pending[slot] && slot_events[slot] != nullptr) {
                try {
                    symmetrix_mh1_tile_v4_detail::sync_event(slot_events[slot]);
                } catch (...) {
                }
            }
            slot_event_pending[slot] = false;
        }
    }
    void clear_pending_events() noexcept
    {
        slot_event_pending = {false, false};
    }
    ~Mh1TileV4RuntimeState() noexcept
    {
        wait_all_slots();
        for (auto& ev : slot_events)
            symmetrix_mh1_tile_v4_detail::destroy_event(ev);
    }
#else
    void wait_slot(std::size_t) noexcept {}
    void mark_slot(const Kokkos::DefaultExecutionSpace&, std::size_t) noexcept {}
    void wait_all_slots() noexcept {}
    void clear_pending_events() noexcept {}
#endif

    void reset_device_tile_buffers()
    {
        wait_all_slots();
        for (std::size_t slot = 0; slot < 2; ++slot) {
            pin_feature_types[slot] = {};
            pin_num_neigh[slot] = {};
            pin_neigh_indices[slot] = {};
            pin_neigh_types[slot] = {};
            pin_xyz[slot] = {};
            pin_radii[slot] = {};
            pin_local_to_global[slot] = {};
        }
        dev_feature_types = {};
        dev_num_neigh = {};
        dev_neigh_indices = {};
        dev_neigh_types = {};
        dev_xyz = {};
        dev_radii = {};
        dev_local_to_global = {};
        for (std::size_t l = 0; l < 3; ++l) {
            layer_active_counts[l] = {};
            layer_receiver_offsets[l] = {};
            layer_type_counts[l] = {};
            layer_type_offsets[l] = {};
        }
        polar_tile_seed_storage = {};
    }
};

template <typename Precision>
typename MaceBackboneKokkosT<Precision>::Mh1TileV4RuntimeState&
MaceBackboneKokkosT<Precision>::ensure_mh1_tile_v4_state()
{
    if (!mh1_tile_v4_state_)
        mh1_tile_v4_state_ = std::make_shared<Mh1TileV4RuntimeState>();
    return *mh1_tile_v4_state_;
}

template <typename Precision>
void MaceBackboneKokkosT<Precision>::set_mh1_tile_v4_options(
    const bool enabled,
    const std::int64_t tile_atoms,
    const std::size_t memory_budget_bytes)
{
    if (tile_atoms < 0)
        throw std::invalid_argument(
            "MH1 tile-v4 tile_atoms must be non-negative.");
    mh1_tile_v4_plan_active_ = enabled;
    mh1_tile_v4_tile_atoms_request_ = enabled ? tile_atoms : 0;
    mh1_tile_v4_memory_budget_bytes_ = enabled ? memory_budget_bytes : 0;
}

template <typename Precision>
std::map<std::string, std::string>
MaceBackboneKokkosT<Precision>::mh1_tile_v4_report() const
{
    return {
        {"plan", mh1_tile_v4_last_plan_id_.empty()
            ? std::string("mh1-pipeline-v4-tiled")
            : mh1_tile_v4_last_plan_id_},
        {"enabled", mh1_tile_v4_plan_active_ ? "true" : "false"},
        {"layers", std::to_string(interactions.size())},
        {"system_atoms", std::to_string(mh1_tile_v4_last_system_atoms_)},
        {"tile_atoms", std::to_string(mh1_tile_v4_last_tile_atoms_)},
        {"tile_count", std::to_string(mh1_tile_v4_last_tile_count_)},
        {"max_tile_owned", std::to_string(mh1_tile_v4_last_max_tile_owned_)},
        {"max_tile_active_nodes",
            std::to_string(mh1_tile_v4_last_max_tile_active_nodes_)},
        {"max_tile_feature_nodes",
            std::to_string(mh1_tile_v4_last_max_tile_feature_nodes_)},
        {"max_tile_edges", std::to_string(mh1_tile_v4_last_max_tile_edges_)},
        {"workspace_peak_bytes",
            std::to_string(mh1_tile_v4_last_workspace_peak_bytes_)},
        {"persistent_bytes",
            std::to_string(mh1_tile_v4_last_persistent_bytes_)},
        {"spatial_search_backend", mh1_tile_v4_spatial_search_backend_},
    };
}

template <typename Precision>
void MaceBackboneKokkosT<Precision>::validate_mh1_tile_v4_admission(
    const double volume,
    const std::span<const int> pbc,
    const bool include_stress) const
{
    if (!mh1_pipeline_ready_)
        throw std::logic_error(
            "MH1 tile-v4 requires a loaded MH1 stage bundle.");
    if (mh1_exchange_)
        throw std::invalid_argument(
            "MH1 tile-v4 does not support MPI halo exchange / distributed ranks.");
    if (mh1_walk_tiled_)
        throw std::invalid_argument(
            "MH1 tile-v4 conflicts with MH1 node-grid tiling (tile_mode='tiled').");
    const std::size_t depth = interactions.size();
    if (depth < 1
        || depth > static_cast<std::size_t>(
            symmetrix::spatial_tiles::SpatialTileGraph::kMaxLayers))
        throw std::invalid_argument(
            "MH1 tile-v4 supports 1-, 2-, and 3-layer models only.");
    if (pbc.size() != 3)
        throw std::invalid_argument("MH1 tile-v4 requires 3 PBC flags.");
    if (include_stress) {
        if (!std::isfinite(volume) || !(volume > 0.0) || !(volume < 1.0e300))
            throw std::invalid_argument(
                "MH1 tile-v4 stress evaluation requires a positive finite cell volume.");
    }
}

template <typename Precision>
std::array<std::size_t, 2>
MaceBackboneKokkosT<Precision>::mh1_tile_v4_per_unit_workspace_bytes() const
{
    using namespace symmetrix_mh1_tile_v4_detail;
    if (!mh1_walk_plan_)
        return {4096u, 512u};
    const auto& plan = *mh1_walk_plan_;
    const std::size_t depth = plan.topology.layers;
    const std::size_t s = sizeof(Precision);
    std::size_t per_node = 0;
    per_node = checked_add(per_node, checked_mul(plan.widths.layers[0].layer_input, s));
    per_node = checked_add(per_node, sizeof(double) * 4u + sizeof(std::int32_t) * 16u);
    std::size_t max_up = 0;
    for (std::size_t l = 0; l < depth; ++l) {
        const auto& w = plan.widths.layers[l];
        max_up = std::max(max_up, w.up);
        std::size_t layer_elems = 0;
        layer_elems = checked_add(layer_elems, w.layer_input * 3u);
        layer_elems = checked_add(layer_elems, w.messages * 2u);
        layer_elems = checked_add(layer_elems, w.layer_output * 5u);
        layer_elems = checked_add(layer_elems, w.up * 2u);
        layer_elems = checked_add(layer_elems, w.pre_gate * 4u);
        layer_elems = checked_add(layer_elems, w.interaction_output * 3u);
        layer_elems = checked_add(layer_elems, w.gated * 2u);
        per_node = checked_add(per_node, checked_mul(layer_elems, s));
        per_node = checked_add(per_node, sizeof(Precision) * 2u); // density + adj
    }
    per_node = checked_add(per_node, checked_mul(max_up, s)); // source_adjoint
    const std::size_t per_edge =
        checked_add(
            checked_mul(static_cast<std::size_t>(num_lm) + 3u, s),
            sizeof(double) * 7u + sizeof(std::int64_t) * 2u
                + sizeof(std::int32_t) * 6u);
    return {std::max<std::size_t>(per_node, 256u),
        std::max<std::size_t>(per_edge, 64u)};
}

template <typename Precision>
bool MaceBackboneKokkosT<Precision>::maybe_reset_mh1_tile_v4_workspace(
    const std::int64_t resolved_tile_atoms,
    const std::size_t memory_budget_bytes)
{
    const bool budget_tightened =
        memory_budget_bytes > 0
        && (mh1_tile_v4_workspace_budget_ == 0
            || memory_budget_bytes < mh1_tile_v4_workspace_budget_);
    const bool tile_shrank =
        mh1_tile_v4_workspace_owned_
        && mh1_tile_v4_workspace_tile_atoms_ > 0
        && resolved_tile_atoms < mh1_tile_v4_workspace_tile_atoms_;
    if (!mh1_tile_v4_workspace_owned_ || tile_shrank || budget_tightened) {
        factorized_execution_space.fence("MH1 tile-v4 workspace reset");
        if (mh1_walk_plan_) {
            mh1_compact_graph_ = nullptr;
            mh1_walk_plan_->workspace =
                std::make_shared<
                    symmetrix::mh1_pipeline::Mh1PipelineWorkspaceT<Precision>>();
            mh1_walk_plan_->parameters_filled = false;
            mh1_walk_plan_->derived_graph_valid = false;
            mh1_walk_plan_->topology_reused = false;
        }
        retained_layer_features.clear();
        retained_layer_products.clear();
        retained_product_contraction_storage = {};
        retained_product_input_storage = {};
        retained_product_skip_storage = {};
        retained_product_embedding_storage = {};
        layer_product_seed_native_storage = {};
        layer_product_seed_contraction_storage = {};
        layer_product_seed_propagation_storage = {};
        layer_product_seed_propagation_valid = false;
        layer_product_seeds.clear();
        layer_product_seed_storage.clear();
        if (mh1_tile_v4_state_)
            mh1_tile_v4_state_->reset_device_tile_buffers();
        mh1_tile_v4_workspace_owned_ = true;
        mh1_tile_v4_workspace_tile_atoms_ = resolved_tile_atoms;
        mh1_tile_v4_workspace_budget_ = memory_budget_bytes;
        return true;
    }
    if (resolved_tile_atoms > mh1_tile_v4_workspace_tile_atoms_)
        mh1_tile_v4_workspace_tile_atoms_ = resolved_tile_atoms;
    if (memory_budget_bytes == 0 || memory_budget_bytes > mh1_tile_v4_workspace_budget_)
        mh1_tile_v4_workspace_budget_ = memory_budget_bytes;
    return false;
}

template <typename Precision>
void MaceBackboneKokkosT<Precision>::ensure_mh1_tile_v4_workspace(
    const std::size_t n_active,
    const std::size_t n_edges,
    const std::size_t n_feat)
{
    using namespace symmetrix::mh1_pipeline;
    if (!mh1_walk_plan_)
        throw std::logic_error("MH1 tile-v4 has no prepared walk plan.");
    auto& plan = *mh1_walk_plan_;
    auto& workspace = *plan.workspace;
    workspace.tile_mode = Mh1PipelineTileMode::untiled;
    ensure_mh1_pipeline_workspace(
        workspace, plan.topology, plan.widths, n_active, n_edges, n_feat);
    ensure_mh1_pipeline_forward_scratch(
        workspace.forward, plan.topology, plan.widths, n_active, n_edges,
        static_cast<std::size_t>(num_lm), plan.embedding_model_indices.size());
    std::size_t message_edge_harmonics = 0;
    std::size_t message_output = 0;
    for (std::size_t layer = 0; layer < plan.topology.layers; ++layer) {
        message_edge_harmonics = std::max(
            message_edge_harmonics, plan.message_edge_harmonics[layer]);
        message_output = std::max(message_output, plan.message_output[layer]);
    }
    ensure_mh1_pipeline_reverse_scratch(
        workspace.reverse, plan.topology, plan.widths, n_active, n_edges,
        message_edge_harmonics, message_output);
    if (n_feat > n_active) {
        workspace.forward.node_species.reserve(n_feat);
        for (std::size_t layer = 0; layer < plan.topology.layers; ++layer)
            workspace.reverse.source_adjoint.reserve(
                n_feat * plan.widths.layers[layer].up);
    }
    mh1_compact_graph_ = &workspace.compact;
    if (plan.parameters_filled)
        return;

    for (std::size_t layer = 0; layer < plan.topology.layers; ++layer) {
        for (std::size_t field = 0; field < 7; ++field) {
            const auto dynamic =
                mh1_pipeline_node_program_pack_fields[layer][field];
            fill_mh1_pipeline_parameter_arena(
                workspace, dynamic, plan.pack_fields[layer][field]);
        }
        const auto copy_field = [&](const Mh1PipelineDynamicField field,
                                    const std::vector<Precision>& values) {
            fill_mh1_pipeline_parameter_arena(workspace, field, values);
        };
        copy_field(
            layer == 0
                ? Mh1PipelineDynamicField::layer_0_folded_correlation_coefficients
                : layer == 1
                    ? Mh1PipelineDynamicField::layer_1_folded_correlation_coefficients
                    : Mh1PipelineDynamicField::layer_2_folded_correlation_coefficients,
            plan.product_parameters[layer]);
        copy_field(
            layer == 0
                ? Mh1PipelineDynamicField::layer_0_product_tree_weights
                : layer == 1
                    ? Mh1PipelineDynamicField::layer_1_product_tree_weights
                    : Mh1PipelineDynamicField::layer_2_product_tree_weights,
            plan.product_tree_weights[layer]);
        copy_field(
            layer == 0
                ? Mh1PipelineDynamicField::layer_0_readout
                : layer == 1
                    ? Mh1PipelineDynamicField::layer_1_readout
                    : Mh1PipelineDynamicField::layer_2_readout,
            plan.readout_parameters[layer]);
    }
    auto& tables = workspace.read_only_tables;
    tables.radial_basis =
        plan.radial_basis.empty() ? nullptr : plan.radial_basis.data();
    tables.atomic_energies =
        plan.atomic_energies.empty() ? nullptr : plan.atomic_energies.data();
    if constexpr (Mh1PipelineWalkPlan::device_mirrored)
        tables.atomic_energies_device = plan.atomic_energies.empty()
            ? nullptr
            : plan.atomic_energies_device.data();
    tables.cutoff = plan.cutoff;
    tables.scale = plan.scale;
    tables.shift = plan.shift;
    if (!mh1_reduced_model_)
        throw std::logic_error("MH1 tile-v4 has no load-time reduced model.");
    const std::size_t h0_rows = mh1_selected_model_indices_host_.size();
    if (h0_rows == 0)
        throw std::logic_error("MH1 tile-v4 has no exported h0 species rows.");
    const auto h0_table = [&](const char* name) {
        const auto& values = mh1_reduced_model_->arrays.at(name);
        return std::vector<Precision>(values.begin(), values.end());
    };
    const auto h0_up = h0_table("h0_up");
    const auto h0_skip = h0_table("h0_skip");
    const auto h0_residual = h0_table("h0_residual");
    const std::vector<std::int32_t> h0_model_indices(
        mh1_selected_model_indices_host_.begin(),
        mh1_selected_model_indices_host_.end());
    fill_mh1_pipeline_h0_tables(
        workspace, h0_up, h0_up.size() / h0_rows, h0_skip,
        h0_skip.size() / h0_rows, h0_residual, h0_residual.size() / h0_rows,
        h0_model_indices);
    const auto h1_bias = plan.topology.layers == 1
        ? std::vector<Precision>{}
        : h0_table("H1_bias");
    if (plan.topology.layers == 3)
        workspace.h2_zero_bias.resize(h0_rows * plan.widths.layers[2].up);
    const auto& shift_values =
        mh1_reduced_model_->arrays.at("atomic_energy_shift");
    const std::vector<double> atomic_energy_shift(
        shift_values.begin(), shift_values.end());
    fill_mh1_pipeline_h1_tables(
        workspace, h1_bias, h1_bias.size() / h0_rows, atomic_energy_shift);
    plan.parameters_filled = true;
}

template <typename Precision>
void MaceBackboneKokkosT<Precision>::mh1_tile_v4_execute_tile(
    const symmetrix::spatial_tiles::SpatialTileGraph& tile,
    const std::size_t staging_slot,
    const bool strict_budget,
    const bool run_reverse,
    const bool scatter_energies,
    const bool scatter_polar_features,
    const bool inject_polar_seed,
    const bool include_forces,
    const bool include_stress,
    const double volume,
    const Kokkos::View<double*> global_energies,
    const Kokkos::View<double*> global_forces,
    const Kokkos::View<double*> global_stress,
    const std::vector<Kokkos::View<Precision**, Kokkos::LayoutRight>>*
        polar_global_features,
    const Kokkos::View<const Precision**, Kokkos::LayoutRight>*
        polar_global_seed,
    std::size_t& stage_launches_out,
    std::size_t& peak_workspace_bytes_out,
    symmetrix::spatial_tiles::KokkosSpatialTileSearch* const device_search)
{
    using namespace symmetrix::mh1_pipeline;
    using namespace symmetrix_mh1_tile_v4_detail;

    const std::size_t n_own = static_cast<std::size_t>(tile.num_owned);
    const std::size_t n_active = static_cast<std::size_t>(tile.num_active);
    const std::size_t n_feat = static_cast<std::size_t>(tile.num_features);
    const std::size_t n_edges = static_cast<std::size_t>(tile.num_total_edges);
    if (n_own == 0)
        return;

    auto& state = ensure_mh1_tile_v4_state();
    auto& plan = *mh1_walk_plan_;
    auto& workspace = *plan.workspace;
    const std::size_t depth = plan.topology.layers;
    auto& exec = factorized_execution_space;

    // 1. Stage tile arrays to execution space (0 steady-state mallocs).
    state.wait_slot(staging_slot);
    Kokkos::View<int*> tile_feature_types;
    Kokkos::View<int*> tile_num_neigh;
    Kokkos::View<int*> tile_neigh_indices;
    Kokkos::View<int*> tile_neigh_types;
    Kokkos::View<double*> tile_xyz;
    Kokkos::View<double*> tile_radii;
    Kokkos::View<int*> tile_local_to_global;
    upload_pinned_to_subview(
        exec, state.dev_feature_types, state.pin_feature_types[staging_slot],
        tile_feature_types, tile.feature_types.data(), n_feat, strict_budget,
        "mh1 tile_v4 feature_types", "mh1 tile_v4 pin feature_types");
    upload_pinned_to_subview(
        exec, state.dev_num_neigh, state.pin_num_neigh[staging_slot],
        tile_num_neigh, tile.num_neigh.data(), n_active, strict_budget,
        "mh1 tile_v4 num_neigh", "mh1 tile_v4 pin num_neigh");
    upload_pinned_to_subview(
        exec, state.dev_local_to_global, state.pin_local_to_global[staging_slot],
        tile_local_to_global, tile.local_to_global.data(), n_feat, strict_budget,
        "mh1 tile_v4 local_to_global", "mh1 tile_v4 pin local_to_global");
    if (device_search != nullptr && tile.neigh_indices.empty()) {
        device_search->materialize_tile_edges(
            exec, tile_local_to_global, n_edges, strict_budget,
            state.dev_neigh_indices, state.dev_neigh_types,
            tile_neigh_indices, tile_neigh_types, tile_xyz, tile_radii);
    } else {
        upload_pinned_to_subview(
            exec, state.dev_neigh_indices, state.pin_neigh_indices[staging_slot],
            tile_neigh_indices, tile.neigh_indices.data(), n_edges, strict_budget,
            "mh1 tile_v4 neigh_indices", "mh1 tile_v4 pin neigh_indices");
        upload_pinned_to_subview(
            exec, state.dev_neigh_types, state.pin_neigh_types[staging_slot],
            tile_neigh_types, tile.neigh_types.data(), n_edges, strict_budget,
            "mh1 tile_v4 neigh_types", "mh1 tile_v4 pin neigh_types");
        upload_pinned_to_subview(
            exec, state.dev_xyz, state.pin_xyz[staging_slot],
            tile_xyz, tile.xyz.data(), 3 * n_edges, strict_budget,
            "mh1 tile_v4 xyz", "mh1 tile_v4 pin xyz");
        upload_pinned_to_subview(
            exec, state.dev_radii, state.pin_radii[staging_slot],
            tile_radii, tile.radii.data(), n_edges, strict_budget,
            "mh1 tile_v4 radii", "mh1 tile_v4 pin radii");
    }
    state.mark_slot(exec, staging_slot);

    // 2. Ensure tile-bounded MH1 workspace.
    ensure_mh1_tile_v4_workspace(n_active, n_edges, n_feat);

    // 3. Compact the tile active graph on-device.
    {
        Mh1PipelineCompactTopologyT<Precision> topology;
        topology.num_nodes = n_active;
        topology.num_feature_nodes = n_feat;
        topology.capacity = n_edges;
        topology.node_types = tile_feature_types.data();
        topology.num_neigh = tile_num_neigh.data();
        topology.sources = n_edges > 0 ? tile_neigh_indices.data() : nullptr;
        topology.neigh_types = n_edges > 0 ? tile_neigh_types.data() : nullptr;
        topology.global_types = plan.forward_tables[0].device != nullptr
            ? plan.forward_tables[0].device->global_types
            : plan.forward_tables[0].global_types;
        topology.global_type_count = plan.forward_tables[0].global_type_count;
        topology.cutoff = plan.cutoff;

        Mh1PipelineCompactGeometryT<Precision> geometry;
        geometry.mode = Mh1PipelineCompactMode::explicit_geometry;
        geometry.xyz = n_edges > 0 ? tile_xyz.data() : nullptr;
        geometry.radius = n_edges > 0 ? tile_radii.data() : nullptr;

        compact_mh1_pipeline_graph(workspace.compact, topology, geometry, true);
    }

    // 4. Build per-layer masked receiver CSR prefixes for layers l >= 1.
    const std::size_t type_stride = workspace.compact.evaluated_type_count + 1;
    for (std::size_t layer = 1; layer < depth; ++layer) {
        const std::size_t layer_nodes =
            static_cast<std::size_t>(tile.layer_active_nodes[layer]);
        const std::int32_t layer_edges =
            static_cast<std::int32_t>(tile.layer_edge_counts[layer]);
        ensure_dev_storage(
            exec, state.layer_active_counts[layer], n_active, strict_budget,
            "mh1 tile_v4 layer active_counts");
        ensure_dev_storage(
            exec, state.layer_receiver_offsets[layer], n_active + 1,
            strict_budget, "mh1 tile_v4 layer receiver_offsets");
        ensure_dev_storage(
            exec, state.layer_type_counts[layer], n_active * type_stride,
            strict_budget, "mh1 tile_v4 layer type_counts");
        ensure_dev_storage(
            exec, state.layer_type_offsets[layer], n_active * type_stride,
            strict_budget, "mh1 tile_v4 layer type_offsets");
        build_masked_layer_csr(
            exec,
            workspace.compact.active_counts,
            workspace.compact.receiver_offsets,
            workspace.compact.type_counts,
            workspace.compact.type_offsets,
            state.layer_active_counts[layer],
            state.layer_receiver_offsets[layer],
            state.layer_type_counts[layer],
            state.layer_type_offsets[layer],
            n_active, layer_nodes, layer_edges, type_stride);
    }

    // Helper to temporarily swap compact CSR to layer l's masked prefix
    // (pure view-handle swap, 0 allocations, RAII-safe).
    struct LayerCsrGuard {
        Mh1PipelineCompactGraphT<Precision>& compact;
        Kokkos::View<std::int32_t*> saved_active;
        Kokkos::View<std::int32_t*> saved_offsets;
        Kokkos::View<std::int32_t*> saved_tcounts;
        Kokkos::View<std::int32_t*> saved_toffsets;
        bool active = false;

        LayerCsrGuard(
            Mh1PipelineCompactGraphT<Precision>& c,
            const std::size_t layer,
            Mh1TileV4RuntimeState& s)
            : compact(c)
        {
            if (layer > 0) {
                saved_active = compact.active_counts;
                saved_offsets = compact.receiver_offsets;
                saved_tcounts = compact.type_counts;
                saved_toffsets = compact.type_offsets;
                compact.active_counts = s.layer_active_counts[layer];
                compact.receiver_offsets = s.layer_receiver_offsets[layer];
                compact.type_counts = s.layer_type_counts[layer];
                compact.type_offsets = s.layer_type_offsets[layer];
                active = true;
            }
        }
        ~LayerCsrGuard()
        {
            if (active) {
                compact.active_counts = saved_active;
                compact.receiver_offsets = saved_offsets;
                compact.type_counts = saved_tcounts;
                compact.type_offsets = saved_toffsets;
            }
        }
    };

    // 5. Assemble forward graph/embedding views (no full-N host mirrors needed;
    //    host builds read tile vectors directly, device builds read device views).
    Mh1PipelineForwardGraphDeviceT<Precision> fwd_device{};
    Mh1PipelineReverseGraphDeviceT<Precision> rev_device{};
    if constexpr (Mh1PipelineWalkPlan::device_mirrored) {
        fwd_device.node_types = tile_feature_types.data();
        fwd_device.neigh_types = n_edges > 0 ? tile_neigh_types.data() : nullptr;
        fwd_device.num_neigh = tile_num_neigh.data();
        fwd_device.sources = n_edges > 0 ? tile_neigh_indices.data() : nullptr;
        rev_device.node_types = fwd_device.node_types;
        rev_device.neigh_types = fwd_device.neigh_types;
        rev_device.num_neigh = fwd_device.num_neigh;
        rev_device.sources = fwd_device.sources;
    }

    Mh1PipelineForwardGraphT<Precision> forward_graph;
    forward_graph.num_nodes = n_active;
    forward_graph.num_edges = n_edges;
    forward_graph.node_types = tile.feature_types.data();
    forward_graph.neigh_types = n_edges > 0 ? tile.neigh_types.data() : nullptr;
    forward_graph.num_neigh = tile.num_neigh.data();
    forward_graph.sources = n_edges > 0 ? tile.neigh_indices.data() : nullptr;
    forward_graph.harmonics_extent = static_cast<std::size_t>(num_lm);
    forward_graph.device =
        Mh1PipelineWalkPlan::device_mirrored ? &fwd_device : nullptr;
    forward_graph.compact_prepared = true;

    Mh1PipelineForwardEmbeddingProgramT<Precision> embedding;
    embedding.num_attributes = plan.embedding_model_indices.size();
    embedding.num_instructions = plan.embedding_path_weights.size();
    embedding.output_dimension = plan.embedding_output_mask.size();
    embedding.model_indices = plan.embedding_model_indices.data();
    embedding.instructions = plan.embedding_instructions.empty()
        ? nullptr
        : plan.embedding_instructions.data();
    embedding.path_weights = plan.embedding_path_weights.empty()
        ? nullptr
        : plan.embedding_path_weights.data();
    embedding.weights = plan.embedding_weights.empty()
        ? nullptr
        : plan.embedding_weights.data();
    embedding.output_mask = plan.embedding_output_mask.empty()
        ? nullptr
        : plan.embedding_output_mask.data();
    embedding.device = Mh1PipelineWalkPlan::device_mirrored
        ? &plan.embedding_device
        : nullptr;

    // Always use legacy l0 inside spatial tiles for uniform 1L/2L/3L + HIP/CUDA
    // support without extra tile phi0/dphi0 buffers.
    plan.forward_tables[0].factored_requested = false;

    const auto generation = mh1_pipeline_bundle_generation_;
    const bool saved_retain = retain_layer_features;
    const bool need_retain_features = scatter_polar_features;
    retain_layer_features = need_retain_features;
    struct RetainGuard {
        bool& flag;
        bool prev;
        ~RetainGuard() { flag = prev; }
    } retain_guard{retain_layer_features, saved_retain};

    // Defensive guard: ensure no stale batch atom offsets slice tile products.
    const auto saved_atom_offsets = retained_product_atom_offsets_;
    retained_product_atom_offsets_ = {};
    struct AtomOffsetsGuard {
        std::span<const std::int64_t>& offsets;
        std::span<const std::int64_t> prev;
        ~AtomOffsetsGuard() noexcept { offsets = prev; }
    } offsets_guard{retained_product_atom_offsets_, saved_atom_offsets};

    // 6. Execute staged MH1 forward across all T layers on the tile.
    auto forward_report = begin_mh1_pipeline_forward(
        workspace, forward_graph, embedding, plan.forward_tables,
        mh1_stage_timing_enabled_);
    execute_mh1_pipeline_embedding(
        workspace, forward_graph, embedding, forward_report);
    for (std::size_t layer = 0; layer < depth; ++layer) {
        const auto& r_mod =
            mh1_pipeline_admitted_module(Mh1StageKind::radial, layer, false);
        const auto& h_mod = mh1_pipeline_admitted_module(
            Mh1StageKind::node_program, layer, false);
        execute_mh1_pipeline_forward_layer_pack(
            workspace, layer, generation, forward_report);
        if (layer == 2) {
            const auto& layout = mh1_layer_retained_feature_layout(layer - 1);
            const auto prefix = layout.level_major_prefix;
            const auto within = layout.level_major_within;
            const auto band = layout.level_major_width;
            const auto product = retained_layer_products.at(layer - 1);
            const std::size_t width = workspace.widths.layers[layer].layer_input;
            if (width != product.extent(1) || n_active != product.extent(0))
                throw std::logic_error(
                    "MH1 tile-v4 third-layer product extent mismatch.");
            auto* output = workspace.slot->layers[layer].embeddings.device_data();
            Kokkos::parallel_for(
                "MH1 tile_v4 third layer input",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(exec, 0, n_active * width),
                KOKKOS_LAMBDA(const std::size_t flat) {
                    const std::size_t c = flat % width;
                    const std::size_t node = flat / width;
                    output[n_active * prefix(c) + node * band(c) + within(c)] =
                        product(node, c);
                });
        }
        execute_mh1_pipeline_forward_layer_up(
            workspace, forward_graph, layer, plan.forward_tables[layer], h_mod,
            forward_report);
        if (layer == 0) {
            execute_mh1_pipeline_forward_layer_route(
                workspace, forward_graph, plan.forward_tables[layer], r_mod,
                h_mod, nullptr, nullptr, forward_report);
        } else {
            execute_mh1_pipeline_forward_layer_probe(
                workspace, forward_graph, layer, generation, generation, h_mod,
                forward_report);
        }
        {
            LayerCsrGuard csr_guard(workspace.compact, layer, state);
            execute_mh1_pipeline_forward_layer_radial(
                workspace, forward_graph, layer, plan.forward_tables[layer],
                r_mod, forward_report);
        }
        execute_mh1_pipeline_forward_layer_h(
            workspace, forward_graph, layer, h_mod, forward_report);
        if (need_retain_features || (depth == 3 && layer + 1 < depth)) {
            auto* contraction =
                workspace.slot->layers[layer].node_program.device_data();
            const auto* input = layer == 0
                ? workspace.slot->node_embeddings.device_data()
                : retained_layer_products.at(layer - 1).data();
            materialize_retained_layer_product(
                static_cast<int>(layer), static_cast<int>(n_active),
                contraction, true, input,
                static_cast<int>(workspace.widths.layers[layer].layer_input),
                layer == 0);
        }
    }
    execute_mh1_pipeline_readout(
        workspace, forward_graph,
        mh1_pipeline_admitted_module(Mh1StageKind::readout, 0, false),
        forward_report);
    execute_mh1_pipeline_energy_tail(workspace, forward_graph, forward_report);

    stage_launches_out += forward_report.radial_block_launches
        + forward_report.node_program_launches
        + forward_report.readout_launches;

    if (scatter_polar_features && polar_global_features != nullptr) {
        const auto& retained = this->layer_features();
        if (retained.size() != depth)
            throw std::logic_error(
                "MH1 tile-v4 polar feature scatter layer count mismatch.");
        for (std::size_t layer = 0; layer < depth; ++layer) {
            const auto& src = retained[layer];
            const auto& dst = polar_global_features->at(layer);
            scatter_owned_features_kernel<Precision>(
                exec, src, tile_local_to_global, dst, n_own, src.extent(1));
        }
    }

    // If ZBL is present and we are NOT running reverse (energy-only or Polar
    // Pass 1), add owned-only ZBL energy before scattering site energies!
    if (has_zbl && !run_reverse && scatter_energies) {
        Mh1PipelineReverseGraphT<Precision> zbl_graph;
        zbl_graph.num_nodes = n_active;
        zbl_graph.num_edges = n_edges;
        zbl_graph.node_types = tile.feature_types.data();
        zbl_graph.neigh_types =
            (n_edges > 0 && !tile.neigh_types.empty()) ? tile.neigh_types.data() : nullptr;
        zbl_graph.num_neigh = tile.num_neigh.data();
        zbl_graph.sources =
            (n_edges > 0 && !tile.neigh_indices.empty()) ? tile.neigh_indices.data() : nullptr;
        zbl_graph.harmonics_extent = static_cast<std::size_t>(num_lm);
        zbl_graph.compact_prepared = true;
        zbl_graph.device =
            Mh1PipelineWalkPlan::device_mirrored ? &rev_device : nullptr;
        Mh1PipelineReverseReport zbl_report;
        Kokkos::deep_copy(exec, workspace.compact.directed_forces, 0.0);
        LayerCsrGuard own_csr(workspace.compact, depth - 1, state);
        execute_mh1_pipeline_zbl(workspace, zbl_graph, zbl_report);
    }

    if (scatter_energies && !run_reverse) {
        scatter_owned_energies_kernel(
            exec, workspace.slot->node_energies.view, tile_local_to_global,
            global_energies, n_own);
    }

    if (!run_reverse) {
        peak_workspace_bytes_out =
            std::max(peak_workspace_bytes_out, workspace.bytes());
        return;
    }

    // 7. Zero halo readout adjoints [n_own, n_active) on EVERY layer before
    //    reverse so only owned atoms' site energies contribute to forces/stress.
    for (std::size_t layer = 0; layer < depth; ++layer) {
        const auto& layout = mh1_layer_retained_feature_layout(layer);
        zero_halo_readout_adjoints_kernel<Precision>(
            exec,
            workspace.slot->layers[layer].node_program_adjoint.device_data(),
            layout.level_major_prefix,
            layout.level_major_within,
            layout.level_major_width,
            n_active, n_own, static_cast<std::size_t>(layout.width));
    }

    // Optional Polar long-range product seed injection (owned rows only).
    struct SeedClearGuard {
        MaceBackboneKokkosT<Precision>* self;
        bool armed = false;
        ~SeedClearGuard()
        {
            if (armed)
                self->clear_layer_product_seed();
        }
    } seed_guard{this, false};

    if (inject_polar_seed && polar_global_seed != nullptr) {
        const std::size_t seed_width = polar_global_seed->extent(1);
        if (state.polar_tile_seed_storage.extent(0) < n_active
            || state.polar_tile_seed_storage.extent(1) != seed_width) {
            if (state.polar_tile_seed_storage.extent(0) > 0)
                exec.fence("MH1 tile-v4 grow polar seed");
            const std::size_t rows = grow_capacity(
                state.polar_tile_seed_storage.extent(0), n_active,
                strict_budget);
            state.polar_tile_seed_storage =
                Kokkos::View<Precision**, Kokkos::LayoutRight>(
                    Kokkos::view_alloc(
                        Kokkos::WithoutInitializing,
                        "mh1 tile_v4 polar tile seed"),
                    rows, seed_width);
        }
        auto tile_seed = Kokkos::subview(
            state.polar_tile_seed_storage,
            Kokkos::make_pair(std::size_t(0), n_active), Kokkos::ALL);
        gather_owned_seed_kernel<Precision>(
            exec, *polar_global_seed, tile_local_to_global, tile_seed,
            n_own, n_active, seed_width);
        Kokkos::View<const Precision**, Kokkos::LayoutRight> const_seed =
            tile_seed;
        this->set_layer_product_seed_flat(const_seed);
        seed_guard.armed = true;
    }

    // 8. Execute staged MH1 reverse across all T layers on the tile.
    Mh1PipelineReverseGraphT<Precision> reverse_graph;
    reverse_graph.num_nodes = n_active;
    reverse_graph.num_edges = n_edges;
    reverse_graph.node_types = tile.feature_types.data();
    reverse_graph.neigh_types = n_edges > 0 ? tile.neigh_types.data() : nullptr;
    reverse_graph.num_neigh = tile.num_neigh.data();
    reverse_graph.sources = n_edges > 0 ? tile.neigh_indices.data() : nullptr;
    reverse_graph.harmonics_extent = static_cast<std::size_t>(num_lm);
    reverse_graph.compact_prepared = true;
    reverse_graph.device =
        Mh1PipelineWalkPlan::device_mirrored ? &rev_device : nullptr;
    reverse_graph.reuse_derived_graph = false;
    reverse_graph.factored_requested = false;

    for (std::size_t layer = 0; layer < workspace.layer_scratch.size(); ++layer)
        workspace.layer_scratch[layer].pre_gate_adjoint.reserve(
            n_active * workspace.widths.layers[layer].pre_gate);

    auto reverse_report = begin_mh1_pipeline_reverse(
        workspace, reverse_graph, plan.reverse_tables, plan.fold, 1.0,
        mh1_stage_timing_enabled_);
    layer_product_seed_propagation_valid = false;
    for (std::size_t layer = depth; layer-- > 0;) {
        merge_mh1_pipeline_product_seed(workspace, layer);
        const auto& r_rev =
            mh1_pipeline_admitted_module(Mh1StageKind::radial, layer, true);
        const auto& h_rev = mh1_pipeline_admitted_module(
            Mh1StageKind::node_program, layer, true);
        execute_mh1_pipeline_reverse_h(
            workspace, reverse_graph, layer, generation, generation,
            plan.reverse_tables[layer], r_rev, h_rev, reverse_report);
        {
            LayerCsrGuard csr_guard(workspace.compact, layer, state);
            execute_mh1_pipeline_reverse_radial(
                workspace, reverse_graph, layer, generation, generation,
                plan.reverse_tables[layer], r_rev, h_rev, reverse_report);
        }
        if (layer == 0)
            continue;
        const auto* projection = (layer == 1) ? &plan.fold : plan.fold.next;
        if (!projection || projection->layer != layer
            || projection->input_dimension
                != workspace.widths.layers[layer].layer_input
            || projection->output_dimension
                != workspace.widths.layers[layer].up)
            throw std::logic_error(
                "MH1 tile-v4 fold descriptor does not match its layer.");
        execute_mh1_pipeline_reverse_fold(
            workspace, *projection,
            plan.reverse_tables[layer].prepared_reverse_weights, h_rev,
            reverse_report);
        if (layer == 2) {
            auto* correction = workspace.reverse.correction.device_data();
            const auto* previous =
                workspace.layer_scratch[layer].previous_adjoint.device_data();
            const std::size_t width = projection->input_dimension;
            using Range = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::size_t>>;
            Kokkos::parallel_for(
                "MH1 tile_v4 second fold join", Range(exec, 0, n_active * width),
                KOKKOS_LAMBDA(const std::size_t flat) {
                    correction[flat] += previous[flat];
                });
            const auto& layout = mh1_layer_retained_feature_layout(layer - 1);
            const auto prefix = layout.level_major_prefix;
            const auto within = layout.level_major_within;
            const auto band = layout.level_major_width;
            const bool accumulate = layer_product_seed_propagation_valid;
            auto& storage = layer_product_seed_propagation_storage;
            if (storage.extent(0) != n_active || storage.extent(1) != width) {
                if (accumulate)
                    throw std::logic_error(
                        "MH1 tile-v4 third-layer skip shape mismatch.");
                storage = Kokkos::View<Precision**, Kokkos::LayoutRight>(
                    "MH1 tile_v4 second fold seed", n_active, width);
            }
            auto propagated = storage;
            auto* seed = workspace.reverse.previous_seed.device_data();
            const auto* readout = workspace.slot->layers[layer - 1]
                                      .node_program_adjoint.device_data();
            Kokkos::parallel_for(
                "MH1 tile_v4 second fold", Range(exec, 0, n_active * width),
                KOKKOS_LAMBDA(const std::size_t flat) {
                    const std::size_t c = flat % width;
                    const std::size_t node = flat / width;
                    const std::size_t index =
                        n_active * prefix(c) + node * band(c) + within(c);
                    propagated(node, c) = correction[index]
                        + (accumulate ? propagated(node, c) : Precision(0));
                    seed[index] = readout[index];
                });
            layer_product_seed_propagation_valid = true;
        }
    }

    if (has_zbl) {
        // Owned-only ZBL pair energy + directed forces so halo pairs are never
        // double-counted across tiles.
        LayerCsrGuard own_csr(workspace.compact, depth - 1, state);
        execute_mh1_pipeline_zbl(workspace, reverse_graph, reverse_report);
    }

    if (scatter_energies) {
        scatter_owned_energies_kernel(
            exec, workspace.slot->node_energies.view, tile_local_to_global,
            global_energies, n_own);
    }

    // 9. Fold tile directed forces and virial/stress into global FP64 buffers.
    const double stress_scale = include_stress ? (-1.0 / volume) : 0.0;
    fold_tile_forces_and_stress_kernel<Precision>(
        exec,
        workspace.compact.directed_forces,
        workspace.compact.sources,
        workspace.compact.receiver_offsets,
        workspace.compact.radius,
        workspace.compact.unit_xyz,
        tile_local_to_global,
        global_forces,
        global_stress,
        n_active,
        include_forces,
        include_stress,
        stress_scale);

    stage_launches_out += reverse_report.node_program_launches
        + reverse_report.radial_launches
        + reverse_report.message_proof_launches;
    peak_workspace_bytes_out =
        std::max(peak_workspace_bytes_out, workspace.bytes());
}

template <typename Precision>
symmetrix::mh1_pipeline::Mh1TileV4Result
MaceBackboneKokkosT<Precision>::compute_mh1_tile_v4_evaluation(
    const std::span<const double> positions,
    const std::span<const int> node_types_in,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const std::int64_t tile_atoms,
    const double volume,
    const std::size_t memory_budget_bytes,
    const bool include_forces,
    const bool include_stress,
    const int num_owned_atoms)
{
    using namespace symmetrix::spatial_tiles;
    using namespace symmetrix_mh1_tile_v4_detail;

    validate_mh1_tile_v4_admission(volume, pbc, include_stress);
    const std::size_t num_atoms = node_types_in.size();
    if (positions.size() != 3 * num_atoms)
        throw std::invalid_argument(
            "MH1 tile-v4 positions length must equal 3 * len(node_types).");
    if (cell.size() != 9)
        throw std::invalid_argument("MH1 tile-v4 requires a 3x3 cell.");
    const std::size_t num_owned = (num_owned_atoms >= 0)
        ? static_cast<std::size_t>(num_owned_atoms)
        : num_atoms;
    if (num_owned_atoms >= 0 && num_owned > num_atoms)
        throw std::invalid_argument(
            "MH1 tile-v4 num_owned_atoms cannot exceed total atom count.");
    if (num_owned < num_atoms && (pbc[0] != 0 || pbc[1] != 0 || pbc[2] != 0))
        throw std::invalid_argument(
            "MH1 tile-v4 owned-plus-ghost mode requires pbc=(0,0,0).");

    symmetrix::mh1_pipeline::Mh1TileV4Result result;
    if (num_owned == 0) {
        if (include_forces)
            result.atom_forces.assign(3 * num_atoms, 0.0);
        if (include_stress)
            result.stress.assign(9, 0.0);
        mh1_tile_v4_last_system_atoms_ = 0;
        mh1_tile_v4_last_tile_count_ = 0;
        mh1_tile_v4_last_tile_atoms_ = 0;
        mh1_tile_v4_last_max_tile_owned_ = 0;
        mh1_tile_v4_last_max_tile_active_nodes_ = 0;
        mh1_tile_v4_last_max_tile_feature_nodes_ = 0;
        mh1_tile_v4_last_max_tile_edges_ = 0;
        mh1_tile_v4_last_workspace_peak_bytes_ = 0;
        return result;
    }

    auto& state = ensure_mh1_tile_v4_state();
    auto& exec = factorized_execution_space;
    const int depth = static_cast<int>(interactions.size());

    // 1. Prepare model-static walk plan & pair splines once for global species.
    Kokkos::View<int*> global_types_view;
    upload_pinned_to_subview(
        exec, state.dev_global_types, state.pin_global_types,
        global_types_view, node_types_in.data(), num_atoms, false,
        "mh1 tile_v4 global_types", "mh1 tile_v4 pin global_types");
    exec.fence("MH1 tile-v4 global species upload");
    if (!mh1_walk_plan_)
        mh1_walk_plan_ = std::make_shared<Mh1PipelineWalkPlan>();
    mh1_walk_plan_->topology_reused = false;
    mh1_walk_plan_->derived_graph_valid = false;
    nlohmann::json walk_plan_scratch;
    prepare_mh1_pipeline_walk_plan(
        global_types_view, global_types_view, walk_plan_scratch);

    // 2. Build O(N) spatial cell list & plan tile size B.
    build_spatial_cell_list_into(
        positions, node_types_in, cell, pbc, r_cut, model_num_elements,
        state.cell_list, static_cast<int>(num_owned));
    const auto [per_node_bytes, per_edge_bytes] =
        mh1_tile_v4_per_unit_workspace_bytes();
    const std::int64_t resolved_tile_atoms = plan_spatial_tile_atoms(
        state.cell_list, depth, per_node_bytes, per_edge_bytes,
        tile_atoms, memory_budget_bytes, kDefaultAutoTileAtoms);
    const bool strict_budget = memory_budget_bytes > 0;
    maybe_reset_mh1_tile_v4_workspace(resolved_tile_atoms, memory_budget_bytes);

    partition_spatial_morton_tiles_into(
        state.cell_list, resolved_tile_atoms, state.partition);
    const std::size_t num_tiles = state.partition.num_tiles();

    // 3. Allocate/zero persistent O(N) global output accumulators.
    // Energies are owned-only [0, num_owned); forces cover owned + ghosts
    // [0, num_atoms) so LAMMPS reverse_comm sums ghost forces back to owners.
    ensure_dev_storage(
        exec, state.global_node_energies_storage, num_owned, false,
        "mh1 tile_v4 global node energies");
    auto global_node_energies = Kokkos::subview(
        state.global_node_energies_storage,
        Kokkos::make_pair(std::size_t(0), num_owned));
    Kokkos::deep_copy(exec, global_node_energies, 0.0);

    Kokkos::View<double*> global_atom_forces;
    if (include_forces) {
        ensure_dev_storage(
            exec, state.global_atom_forces_storage, 3 * num_atoms, false,
            "mh1 tile_v4 global atom forces");
        global_atom_forces = Kokkos::subview(
            state.global_atom_forces_storage,
            Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
        Kokkos::deep_copy(exec, global_atom_forces, 0.0);
    }

    Kokkos::View<double*> global_stress;
    if (include_stress) {
        ensure_dev_storage(
            exec, state.global_stress_storage, 9, false,
            "mh1 tile_v4 global stress");
        global_stress = Kokkos::subview(
            state.global_stress_storage,
            Kokkos::make_pair(std::size_t(0), std::size_t(9)));
        Kokkos::deep_copy(exec, global_stress, 0.0);
    }

    // 4. Stream tiles (double-buffered producer/consumer overlap on GPUs).
    const bool run_reverse = include_forces || include_stress;
    std::size_t max_owned = 0;
    std::size_t max_active = 0;
    std::size_t max_features = 0;
    std::size_t max_edges = 0;
    std::size_t peak_workspace = 0;
    std::size_t total_stage_launches = 0;

    state.wait_all_slots();
    struct PendingEventsGuard {
        Mh1TileV4RuntimeState& s;
        ~PendingEventsGuard() noexcept { s.wait_all_slots(); }
    } pending_events_guard{state};
    const auto search_mode = resolve_spatial_search_mode();
    const bool use_device_search = (search_mode == SpatialSearchMode::device);
    mh1_tile_v4_spatial_search_backend_ = spatial_search_mode_name(search_mode);
    if (use_device_search) {
        state.device_search.prepare(
            exec, state.cell_list, /*record_shifts=*/false, strict_budget);
    }
    const auto build_tile_into = [&](const std::size_t t, const std::size_t slot,
                                     const bool allow_par) {
        const std::size_t b = state.partition.tile_offsets[t];
        const std::size_t e = state.partition.tile_offsets[t + 1];
        const std::span<const int> owned_slice(
            state.partition.ordered_atoms.data() + b, e - b);
        if (use_device_search) {
            state.device_search.begin_tile(exec, /*record_shifts=*/false);
            build_spatial_tile_graph(
                state.cell_list, owned_slice, depth, state.tile_scratch[slot],
                state.tile_buf[slot], /*record_shifts=*/false, false,
                &state.device_search);
        } else {
            build_spatial_tile_graph(
                state.cell_list, owned_slice, depth, state.tile_scratch[slot],
                state.tile_buf[slot], /*record_shifts=*/false, allow_par);
        }
    };

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (!use_device_search && num_tiles > 1) {
        build_tile_into(0, 0, true);
        for (std::size_t t = 0; t < num_tiles; ++t) {
            const std::size_t cur_slot = t & 1u;
            const std::size_t nxt_slot = (t + 1u) & 1u;
            std::thread producer;
            std::exception_ptr producer_err;
            ThreadJoinGuard join_guard{producer};
            if (t + 1 < num_tiles) {
                producer = std::thread([&, t, nxt_slot]() {
                    try {
                        build_tile_into(t + 1, nxt_slot, true);
                    } catch (...) {
                        producer_err = std::current_exception();
                    }
                });
            }
            const auto& tile = state.tile_buf[cur_slot];
            max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));
            mh1_tile_v4_execute_tile(
                tile, cur_slot, strict_budget, run_reverse,
                /*scatter_energies=*/true, /*scatter_polar_features=*/false,
                /*inject_polar_seed=*/false, include_forces, include_stress,
                volume, global_node_energies, global_atom_forces, global_stress,
                nullptr, nullptr, total_stage_launches, peak_workspace);
            if (producer.joinable())
                producer.join();
            if (producer_err)
                std::rethrow_exception(producer_err);
        }
    } else
#endif
    {
        for (std::size_t t = 0; t < num_tiles; ++t) {
            build_tile_into(t, 0, true);
            const auto& tile = state.tile_buf[0];
            max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));
            mh1_tile_v4_execute_tile(
                tile, 0, strict_budget, run_reverse,
                /*scatter_energies=*/true, /*scatter_polar_features=*/false,
                /*inject_polar_seed=*/false, include_forces, include_stress,
                volume, global_node_energies, global_atom_forces, global_stress,
                nullptr, nullptr, total_stage_launches, peak_workspace,
                use_device_search ? &state.device_search : nullptr);
        }
    }

    // 5. Single-fence pinned D2H readback.
    ensure_pinned_storage(
        state.pin_out_energies, num_owned, false, "mh1 tile_v4 pin out energies");
    auto out_e_host = Kokkos::subview(
        state.pin_out_energies, Kokkos::make_pair(std::size_t(0), num_owned));
    Kokkos::deep_copy(exec, out_e_host, global_node_energies);

    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_f_host;
    if (include_forces) {
        ensure_pinned_storage(
            state.pin_out_forces, 3 * num_atoms, false,
            "mh1 tile_v4 pin out forces");
        out_f_host = Kokkos::subview(
            state.pin_out_forces,
            Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
        Kokkos::deep_copy(exec, out_f_host, global_atom_forces);
    }
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_s_host;
    if (include_stress) {
        ensure_pinned_storage(
            state.pin_out_stress, 9, false, "mh1 tile_v4 pin out stress");
        out_s_host = Kokkos::subview(
            state.pin_out_stress,
            Kokkos::make_pair(std::size_t(0), std::size_t(9)));
        Kokkos::deep_copy(exec, out_s_host, global_stress);
    }
    exec.fence("MH1 tile-v4 evaluation complete");
    state.clear_pending_events();

    // Publish diagnostics & evaluator state.
    mh1_last_walk_ = true;
    ++mh1_walk_evaluations_;
    mh1_walk_stage_launches_ += total_stage_launches;
    mh1_l0_route_ = "legacy";
    mh1_l0_fallback_reason_.clear();
    mh1_tile_v4_last_plan_id_ = "mh1-pipeline-v4-tiled";
    mh1_tile_v4_last_system_atoms_ = num_owned;
    mh1_tile_v4_last_tile_atoms_ = resolved_tile_atoms;
    mh1_tile_v4_last_tile_count_ = num_tiles;
    mh1_tile_v4_last_max_tile_owned_ = max_owned;
    mh1_tile_v4_last_max_tile_active_nodes_ = max_active;
    mh1_tile_v4_last_max_tile_feature_nodes_ = max_features;
    mh1_tile_v4_last_max_tile_edges_ = max_edges;
    mh1_tile_v4_last_workspace_peak_bytes_ = peak_workspace;
    mh1_tile_v4_last_persistent_bytes_ = checked_add(
        checked_add(
            state.cell_list.persistent_bytes(),
            state.tile_scratch[0].bytes()),
        checked_mul(num_owned + 3u * num_atoms + 9u, sizeof(double)));

    result.node_energies.assign(out_e_host.data(), out_e_host.data() + num_owned);
    if (include_forces)
        result.atom_forces.assign(
            out_f_host.data(), out_f_host.data() + 3 * num_atoms);
    if (include_stress)
        result.stress.assign(out_s_host.data(), out_s_host.data() + 9);
    return result;
}

template <typename Precision>
symmetrix::mh1_pipeline::Mh1TileV4Result
MaceBackboneKokkosT<Precision>::compute_mh1_tile_v4_with_barrier(
    const std::span<const double> positions,
    const std::span<const int> node_types_in,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const std::int64_t tile_atoms,
    const double volume,
    const std::size_t memory_budget_bytes,
    const bool include_forces,
    const bool include_stress,
    const std::string_view plan_id,
    const std::size_t polar_feature_dim,
    const std::function<
        Kokkos::View<const Precision**, Kokkos::LayoutRight>(
            const std::vector<
                Kokkos::View<const Precision**, Kokkos::LayoutRight>>&,
            bool&)>& barrier_callback,
    const int num_owned_atoms)
{
    using namespace symmetrix::spatial_tiles;
    using namespace symmetrix_mh1_tile_v4_detail;

    validate_mh1_tile_v4_admission(volume, pbc, include_stress);
    const std::size_t num_atoms = node_types_in.size();
    if (positions.size() != 3 * num_atoms)
        throw std::invalid_argument(
            "Polar tile-v4 positions length must equal 3 * len(node_types).");
    if (cell.size() != 9)
        throw std::invalid_argument("Polar tile-v4 requires a 3x3 cell.");
    if (polar_feature_dim == 0)
        throw std::invalid_argument(
            "Polar tile-v4 requires a positive node feature dimension.");
    const std::size_t num_owned = (num_owned_atoms >= 0)
        ? static_cast<std::size_t>(num_owned_atoms)
        : num_atoms;
    if (num_owned_atoms >= 0 && num_owned > num_atoms)
        throw std::invalid_argument(
            "Polar tile-v4 num_owned_atoms cannot exceed total atom count.");
    if (num_owned < num_atoms && (pbc[0] != 0 || pbc[1] != 0 || pbc[2] != 0))
        throw std::invalid_argument(
            "Polar tile-v4 owned-plus-ghost mode requires pbc=(0,0,0).");

    symmetrix::mh1_pipeline::Mh1TileV4Result result;
    if (num_owned == 0) {
        if (include_forces)
            result.atom_forces.assign(3 * num_atoms, 0.0);
        if (include_stress)
            result.stress.assign(9, 0.0);
        mh1_tile_v4_last_system_atoms_ = 0;
        mh1_tile_v4_last_tile_count_ = 0;
        mh1_tile_v4_last_tile_atoms_ = 0;
        mh1_tile_v4_last_max_tile_owned_ = 0;
        mh1_tile_v4_last_max_tile_active_nodes_ = 0;
        mh1_tile_v4_last_max_tile_feature_nodes_ = 0;
        mh1_tile_v4_last_max_tile_edges_ = 0;
        mh1_tile_v4_last_workspace_peak_bytes_ = 0;
        return result;
    }

    auto& state = ensure_mh1_tile_v4_state();
    auto& exec = factorized_execution_space;
    const int depth = static_cast<int>(interactions.size());
    const std::size_t depth_sz = static_cast<std::size_t>(depth);

    // 1. Prepare model-static walk plan & pair splines once for global species.
    Kokkos::View<int*> global_types_view;
    upload_pinned_to_subview(
        exec, state.dev_global_types, state.pin_global_types,
        global_types_view, node_types_in.data(), num_atoms, false,
        "polar tile_v4 global_types", "polar tile_v4 pin global_types");
    exec.fence("Polar tile-v4 global species upload");
    if (!mh1_walk_plan_)
        mh1_walk_plan_ = std::make_shared<Mh1PipelineWalkPlan>();
    mh1_walk_plan_->topology_reused = false;
    mh1_walk_plan_->derived_graph_valid = false;
    nlohmann::json walk_plan_scratch;
    prepare_mh1_pipeline_walk_plan(
        global_types_view, global_types_view, walk_plan_scratch);

    // 2. Build O(N) spatial cell list & plan tile size B.
    build_spatial_cell_list_into(
        positions, node_types_in, cell, pbc, r_cut, model_num_elements,
        state.cell_list, static_cast<int>(num_owned));
    const auto [per_node_bytes, per_edge_bytes] =
        mh1_tile_v4_per_unit_workspace_bytes();
    const std::int64_t resolved_tile_atoms = plan_spatial_tile_atoms(
        state.cell_list, depth, per_node_bytes, per_edge_bytes,
        tile_atoms, memory_budget_bytes, kDefaultAutoTileAtoms);
    const bool strict_budget = memory_budget_bytes > 0;
    maybe_reset_mh1_tile_v4_workspace(resolved_tile_atoms, memory_budget_bytes);

    partition_spatial_morton_tiles_into(
        state.cell_list, resolved_tile_atoms, state.partition);
    const std::size_t num_tiles = state.partition.num_tiles();

    // 3. Allocate minimal O(N) global buffers: owned energies, owned retained
    //    layer features for the global Polar solver, and optional owned+ghost
    //    forces / unit-volume stress.
    ensure_dev_storage(
        exec, state.global_node_energies_storage, num_owned, false,
        "polar tile_v4 global node energies");
    auto global_node_energies = Kokkos::subview(
        state.global_node_energies_storage,
        Kokkos::make_pair(std::size_t(0), num_owned));
    Kokkos::deep_copy(exec, global_node_energies, 0.0);

    if (state.polar_global_features.size() != depth_sz)
        state.polar_global_features.assign(depth_sz, {});
    std::vector<Kokkos::View<Precision**, Kokkos::LayoutRight>>
        global_feature_views(depth_sz);
    std::vector<Kokkos::View<const Precision**, Kokkos::LayoutRight>>
        const_feature_views(depth_sz);
    for (std::size_t l = 0; l < depth_sz; ++l) {
        auto& storage = state.polar_global_features[l];
        if (storage.extent(0) < num_owned
            || storage.extent(1) != polar_feature_dim) {
            if (storage.extent(0) > 0)
                exec.fence("Polar tile-v4 grow global feature storage");
            storage = Kokkos::View<Precision**, Kokkos::LayoutRight>(
                Kokkos::view_alloc(
                    Kokkos::WithoutInitializing,
                    "polar tile_v4 global layer features"),
                num_owned, polar_feature_dim);
        }
        global_feature_views[l] = Kokkos::subview(
            storage, Kokkos::make_pair(std::size_t(0), num_owned), Kokkos::ALL);
        const_feature_views[l] =
            Kokkos::View<const Precision**, Kokkos::LayoutRight>(
                global_feature_views[l]);
    }

    Kokkos::View<double*> global_atom_forces;
    if (include_forces) {
        ensure_dev_storage(
            exec, state.global_atom_forces_storage, 3 * num_atoms, false,
            "polar tile_v4 global atom forces");
        global_atom_forces = Kokkos::subview(
            state.global_atom_forces_storage,
            Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
        Kokkos::deep_copy(exec, global_atom_forces, 0.0);
    }

    Kokkos::View<double*> global_stress;
    if (include_stress) {
        ensure_dev_storage(
            exec, state.global_stress_storage, 9, false,
            "polar tile_v4 global stress");
        global_stress = Kokkos::subview(
            state.global_stress_storage,
            Kokkos::make_pair(std::size_t(0), std::size_t(9)));
        Kokkos::deep_copy(exec, global_stress, 0.0);
    }

    std::size_t max_owned = 0;
    std::size_t max_active = 0;
    std::size_t max_features = 0;
    std::size_t max_edges = 0;
    std::size_t peak_workspace = 0;
    std::size_t total_stage_launches = 0;

    const auto search_mode = resolve_spatial_search_mode();
    const bool use_device_search = (search_mode == SpatialSearchMode::device);
    mh1_tile_v4_spatial_search_backend_ = spatial_search_mode_name(search_mode);
    if (use_device_search) {
        state.device_search.prepare(
            exec, state.cell_list, /*record_shifts=*/false, strict_budget);
    }

    const auto build_tile_into = [&](const std::size_t t, const std::size_t slot,
                                     const bool allow_par) {
        const std::size_t b = state.partition.tile_offsets[t];
        const std::size_t e = state.partition.tile_offsets[t + 1];
        const std::span<const int> owned_slice(
            state.partition.ordered_atoms.data() + b, e - b);
        if (use_device_search) {
            state.device_search.begin_tile(exec, /*record_shifts=*/false);
            build_spatial_tile_graph(
                state.cell_list, owned_slice, depth, state.tile_scratch[slot],
                state.tile_buf[slot], /*record_shifts=*/false, false,
                &state.device_search);
        } else {
            build_spatial_tile_graph(
                state.cell_list, owned_slice, depth, state.tile_scratch[slot],
                state.tile_buf[slot], /*record_shifts=*/false, allow_par);
        }
    };

    // 4. Pass 1: Forward sweep over spatial tiles (scatter owned SR energies
    //    and owned per-layer retained features into global O(N) arrays).
    state.wait_all_slots();
    struct PendingEventsGuard {
        Mh1TileV4RuntimeState& s;
        ~PendingEventsGuard() noexcept { s.wait_all_slots(); }
    } pending_events_guard{state};
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (!use_device_search && num_tiles > 1) {
        build_tile_into(0, 0, true);
        for (std::size_t t = 0; t < num_tiles; ++t) {
            const std::size_t cur_slot = t & 1u;
            const std::size_t nxt_slot = (t + 1u) & 1u;
            std::thread producer;
            std::exception_ptr producer_err;
            ThreadJoinGuard join_guard{producer};
            if (t + 1 < num_tiles) {
                producer = std::thread([&, t, nxt_slot]() {
                    try {
                        build_tile_into(t + 1, nxt_slot, true);
                    } catch (...) {
                        producer_err = std::current_exception();
                    }
                });
            }
            const auto& tile = state.tile_buf[cur_slot];
            max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));
            mh1_tile_v4_execute_tile(
                tile, cur_slot, strict_budget,
                /*run_reverse=*/false, /*scatter_energies=*/true,
                /*scatter_polar_features=*/true, /*inject_polar_seed=*/false,
                /*include_forces=*/false, /*include_stress=*/false, volume,
                global_node_energies, global_atom_forces, global_stress,
                &global_feature_views, nullptr, total_stage_launches,
                peak_workspace);
            if (producer.joinable())
                producer.join();
            if (producer_err)
                std::rethrow_exception(producer_err);
        }
    } else
#endif
    {
        for (std::size_t t = 0; t < num_tiles; ++t) {
            build_tile_into(t, 0, true);
            const auto& tile = state.tile_buf[0];
            max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));
            mh1_tile_v4_execute_tile(
                tile, 0, strict_budget,
                /*run_reverse=*/false, /*scatter_energies=*/true,
                /*scatter_polar_features=*/true, /*inject_polar_seed=*/false,
                /*include_forces=*/false, /*include_stress=*/false, volume,
                global_node_energies, global_atom_forces, global_stress,
                &global_feature_views, nullptr, total_stage_launches,
                peak_workspace,
                use_device_search ? &state.device_search : nullptr);
        }
    }
    exec.fence("Polar tile-v4 forward sweep before global electrostatic barrier");
    state.clear_pending_events();

    // 5. Global Polar electrostatic / long-range barrier.
    bool run_pass2 = false;
    const Kokkos::View<const Precision**, Kokkos::LayoutRight> global_seed =
        barrier_callback(const_feature_views, run_pass2);

    // 6. Pass 2: Rematerialized reverse sweep over spatial tiles.
    if (run_pass2) {
        if (global_seed.extent(0) != num_owned || global_seed.extent(1) == 0)
            throw std::logic_error(
                "Polar tile-v4 barrier returned an invalid global product seed.");
        state.wait_all_slots();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (!use_device_search && num_tiles > 1) {
            build_tile_into(0, 0, true);
            for (std::size_t t = 0; t < num_tiles; ++t) {
                const std::size_t cur_slot = t & 1u;
                const std::size_t nxt_slot = (t + 1u) & 1u;
                std::thread producer;
                std::exception_ptr producer_err;
                ThreadJoinGuard join_guard{producer};
                if (t + 1 < num_tiles) {
                    producer = std::thread([&, t, nxt_slot]() {
                        try {
                            build_tile_into(t + 1, nxt_slot, true);
                        } catch (...) {
                            producer_err = std::current_exception();
                        }
                    });
                }
                const auto& tile = state.tile_buf[cur_slot];
                mh1_tile_v4_execute_tile(
                    tile, cur_slot, strict_budget,
                    /*run_reverse=*/true, /*scatter_energies=*/false,
                    /*scatter_polar_features=*/false,
                    /*inject_polar_seed=*/true, include_forces, include_stress,
                    volume, global_node_energies, global_atom_forces,
                    global_stress, nullptr, &global_seed, total_stage_launches,
                    peak_workspace);
                if (producer.joinable())
                    producer.join();
                if (producer_err)
                    std::rethrow_exception(producer_err);
            }
        } else
#endif
        {
            for (std::size_t t = 0; t < num_tiles; ++t) {
                // Single-tile case already has tile_buf[0] (and device_search
                // edges) resident from Pass 1.
                if (num_tiles > 1)
                    build_tile_into(t, 0, true);
                const auto& tile = state.tile_buf[0];
                mh1_tile_v4_execute_tile(
                    tile, 0, strict_budget,
                    /*run_reverse=*/true, /*scatter_energies=*/false,
                    /*scatter_polar_features=*/false,
                    /*inject_polar_seed=*/true, include_forces, include_stress,
                    volume, global_node_energies, global_atom_forces,
                    global_stress, nullptr, &global_seed, total_stage_launches,
                    peak_workspace,
                    use_device_search ? &state.device_search : nullptr);
            }
        }
    }

    // 7. Single-fence pinned D2H readback.
    ensure_pinned_storage(
        state.pin_out_energies, num_owned, false, "polar tile_v4 pin out energies");
    auto out_e_host = Kokkos::subview(
        state.pin_out_energies, Kokkos::make_pair(std::size_t(0), num_owned));
    Kokkos::deep_copy(exec, out_e_host, global_node_energies);

    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_f_host;
    if (include_forces) {
        ensure_pinned_storage(
            state.pin_out_forces, 3 * num_atoms, false,
            "polar tile_v4 pin out forces");
        out_f_host = Kokkos::subview(
            state.pin_out_forces,
            Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
        Kokkos::deep_copy(exec, out_f_host, global_atom_forces);
    }
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_s_host;
    if (include_stress) {
        ensure_pinned_storage(
            state.pin_out_stress, 9, false, "polar tile_v4 pin out stress");
        out_s_host = Kokkos::subview(
            state.pin_out_stress,
            Kokkos::make_pair(std::size_t(0), std::size_t(9)));
        Kokkos::deep_copy(exec, out_s_host, global_stress);
    }
    exec.fence("Polar tile-v4 evaluation complete");
    state.clear_pending_events();

    mh1_last_walk_ = true;
    ++mh1_walk_evaluations_;
    mh1_walk_stage_launches_ += total_stage_launches;
    mh1_l0_route_ = "legacy";
    mh1_l0_fallback_reason_.clear();
    mh1_tile_v4_last_plan_id_ = std::string(plan_id);
    mh1_tile_v4_last_system_atoms_ = num_owned;
    mh1_tile_v4_last_tile_atoms_ = resolved_tile_atoms;
    mh1_tile_v4_last_tile_count_ = num_tiles;
    mh1_tile_v4_last_max_tile_owned_ = max_owned;
    mh1_tile_v4_last_max_tile_active_nodes_ = max_active;
    mh1_tile_v4_last_max_tile_feature_nodes_ = max_features;
    mh1_tile_v4_last_max_tile_edges_ = max_edges;
    mh1_tile_v4_last_workspace_peak_bytes_ = peak_workspace;
    const std::size_t feature_barrier_bytes = checked_mul(
        checked_mul(depth_sz, num_owned),
        checked_mul(polar_feature_dim, sizeof(Precision)));
    mh1_tile_v4_last_persistent_bytes_ = checked_add(
        checked_add(
            state.cell_list.persistent_bytes(),
            state.tile_scratch[0].bytes()),
        checked_add(
            checked_mul(num_owned + 3u * num_atoms + 9u, sizeof(double)),
            feature_barrier_bytes));

    result.node_energies.assign(out_e_host.data(), out_e_host.data() + num_owned);
    if (include_forces)
        result.atom_forces.assign(
            out_f_host.data(), out_f_host.data() + 3 * num_atoms);
    if (include_stress)
        result.stress.assign(out_s_host.data(), out_s_host.data() + 9);
    return result;
}
