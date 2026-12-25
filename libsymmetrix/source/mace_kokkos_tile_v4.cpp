#include "mace_kokkos.hpp"
#include "mace_les_kokkos.hpp"

#include "foundation_spatial_tiles.hpp"
#include "foundation_spatial_tiles_device.hpp"
#include "foundation_pipeline_cursor.hpp"
#include "foundation_pipeline_packet.hpp"

#include <Kokkos_Core.hpp>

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
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

constexpr std::int64_t kDefaultTileV4AutoTileAtoms =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    2048;
#else
    512;
#endif

std::size_t grow_capacity(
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

template <typename ExecutionSpace, typename L2gView, typename SrcView, typename DstView>
void scatter_tile_v4_node_energies(
    const ExecutionSpace& execution_space,
    const int n_own,
    const L2gView& l2g,
    const SrcView& src_e,
    const DstView& dst_e)
{
    if (n_own <= 0)
        return;
    Kokkos::parallel_for(
        "tile-v4 scatter tile energies",
        Kokkos::RangePolicy<ExecutionSpace>(execution_space, 0, n_own),
        KOKKOS_LAMBDA(const int local) {
            Kokkos::atomic_add(&dst_e(l2g(local)), src_e(local));
        });
}

template <typename ExecutionSpace, typename SrcView, typename DstView>
void accumulate_tile_v4_field_adj(
    const ExecutionSpace& execution_space,
    const SrcView& src_adj,
    const DstView& dst_adj,
    const int slot_index)
{
    const std::size_t base = 3u * static_cast<std::size_t>(slot_index);
    Kokkos::parallel_for(
        "tile-v4 accumulate field adjoint",
        Kokkos::RangePolicy<ExecutionSpace>(execution_space, 0, 3),
        KOKKOS_LAMBDA(const int c) {
            dst_adj(base + static_cast<std::size_t>(c)) += src_adj(c);
        });
}

template <
    typename ExecutionSpace,
    typename M0View,
    typename M1View,
    typename TypesView,
    typename WeightsH1View,
    typename WeightsM1View,
    typename StagedH2View>
void reconstruct_tile_v4_les_h2(
    const ExecutionSpace& execution_space,
    const int n_own,
    const int ch,
    const M0View& m0,
    const M1View& m1,
    const TypesView& types,
    const WeightsH1View& weights_h1,
    const WeightsM1View& weights_m1,
    const StagedH2View& staged_h2)
{
    if (n_own <= 0 || ch <= 0)
        return;
    const std::size_t ch_sz = static_cast<std::size_t>(ch);
    Kokkos::parallel_for(
        "tile-v4 reconstruct tile LES H2",
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(
            execution_space, std::size_t(0),
            static_cast<std::size_t>(n_own) * ch_sz),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const int row = static_cast<int>(flat / ch_sz);
            const int channel = static_cast<int>(flat % ch_sz);
            const int type = types(row);
            const int base = row * ch;
            double value = 0.0;
            for (int input = 0; input < ch; ++input) {
                value += static_cast<double>(
                        weights_h1(type, input * ch + channel))
                    * static_cast<double>(m0(base + input));
                value += static_cast<double>(
                        weights_m1(input * ch + channel))
                    * static_cast<double>(m1(base + input));
            }
            staged_h2(row, channel) = value;
        });
}

template <
    typename ExecutionSpace,
    typename M0AdjView,
    typename M1AdjView,
    typename WeightsH1View,
    typename WeightsM1View,
    typename ChargeAdjView,
    typename G2View,
    typename W1View,
    typename TypesView,
    typename L2gView>
void inject_tile_v4_les_charge_adjoints(
    const ExecutionSpace& execution_space,
    const int n_own,
    const int ch,
    const M0AdjView& m0_adj,
    const M1AdjView& m1_adj,
    const WeightsH1View& weights_h1,
    const WeightsM1View& weights_m1,
    const ChargeAdjView& charge_adj,
    const G2View& g2,
    const W1View& w1,
    const TypesView& types,
    const L2gView& l2g,
    const double out_scale)
{
    if (n_own <= 0 || ch <= 0)
        return;
    using scalar_t = typename M0AdjView::non_const_value_type;
    const std::size_t ch_sz = static_cast<std::size_t>(ch);
    Kokkos::parallel_for(
        "tile-v4 LES inject tile charge adjoints",
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(
            execution_space, std::size_t(0),
            static_cast<std::size_t>(n_own) * ch_sz),
        KOKKOS_LAMBDA(const std::size_t flat) {
            const int row = static_cast<int>(flat / ch_sz);
            const int channel = static_cast<int>(flat % ch_sz);
            const int type = types(row);
            const double seed = out_scale * charge_adj(l2g(row));
            const int index = row * ch + channel;
            scalar_t m0_val = m0_adj(index);
            scalar_t m1_val = m1_adj(index);
            m0_val += static_cast<scalar_t>(
                seed * static_cast<double>(w1(channel)));
            for (int input = 0; input < ch; ++input) {
                const double h2_seed = seed * g2(row, input);
                m0_val += static_cast<scalar_t>(
                    h2_seed * static_cast<double>(
                        weights_h1(type, channel * ch + input)));
                m1_val += static_cast<scalar_t>(
                    h2_seed * static_cast<double>(
                        weights_m1(channel * ch + input)));
            }
            m0_adj(index) = m0_val;
            m1_adj(index) = m1_val;
        });
}

template <typename ExecutionSpace>
void launch_multi_tile_verlet_classify(
    const ExecutionSpace& exec,
    const int n_cand_edges,
    const double r_cut,
    const Kokkos::View<const double*>& global_positions,
    const Kokkos::View<const double*>& global_cell,
    const Kokkos::View<const int*>& local_to_global,
    const Kokkos::View<const int*>& cand_receivers,
    const Kokkos::View<const int*>& cand_sources,
    const Kokkos::View<const int*>& cand_shifts,
    const Kokkos::View<double*>& temp_xyz,
    const Kokkos::View<double*>& temp_radii,
    const Kokkos::View<int*>& active_flags)
{
    if (n_cand_edges <= 0)
        return;
    const double cutoff_sq = r_cut * r_cut;
    Kokkos::parallel_for(
        "tile-v4 multi-tile verlet classify",
        Kokkos::RangePolicy<ExecutionSpace>(exec, 0, n_cand_edges),
        KOKKOS_LAMBDA(const int e) {
            const int g_rec = local_to_global(cand_receivers(e));
            const int g_src = local_to_global(cand_sources(e));
            const double sx = static_cast<double>(cand_shifts(3 * e));
            const double sy = static_cast<double>(cand_shifts(3 * e + 1));
            const double sz = static_cast<double>(cand_shifts(3 * e + 2));
            const double dx = global_positions(3 * g_src) - global_positions(3 * g_rec)
                + sx * global_cell(0) + sy * global_cell(3) + sz * global_cell(6);
            const double dy = global_positions(3 * g_src + 1) - global_positions(3 * g_rec + 1)
                + sx * global_cell(1) + sy * global_cell(4) + sz * global_cell(7);
            const double dz = global_positions(3 * g_src + 2) - global_positions(3 * g_rec + 2)
                + sx * global_cell(2) + sy * global_cell(5) + sz * global_cell(8);
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double r = (d2 > 0.0) ? Kokkos::sqrt(d2) : 0.0;
            temp_xyz(3 * e) = dx;
            temp_xyz(3 * e + 1) = dy;
            temp_xyz(3 * e + 2) = dz;
            temp_radii(e) = r;
            active_flags(e) = (d2 > 0.0 && d2 < cutoff_sq && r < r_cut) ? 1 : 0;
        });
}

template <typename ExecutionSpace>
void launch_multi_tile_verlet_prune_halo(
    const ExecutionSpace& exec,
    const int n_act,
    const int n_own_cand_edges,
    const int n_cand_edges,
    const Kokkos::View<const int*>& cand_receivers,
    const Kokkos::View<const int*>& cand_sources,
    const Kokkos::View<int*>& halo_needed,
    const Kokkos::View<int*>& active_flags)
{
    if (n_cand_edges <= n_own_cand_edges || n_act <= 0)
        return;
    Kokkos::deep_copy(
        exec,
        Kokkos::subview(
            halo_needed,
            Kokkos::make_pair(std::size_t(0), static_cast<std::size_t>(n_act))),
        0);
    if (n_own_cand_edges > 0) {
        Kokkos::parallel_for(
            "tile-v4 verlet mark active halo",
            Kokkos::RangePolicy<ExecutionSpace>(exec, 0, n_own_cand_edges),
            KOKKOS_LAMBDA(const int e) {
                if (active_flags(e) != 0) {
                    const int src = cand_sources(e);
                    if (src < n_act)
                        halo_needed(src) = 1;
                }
            });
    }
    Kokkos::parallel_for(
        "tile-v4 verlet prune inactive halo edges",
        Kokkos::RangePolicy<ExecutionSpace>(exec, n_own_cand_edges, n_cand_edges),
        KOKKOS_LAMBDA(const int e) {
            if (active_flags(e) != 0 && halo_needed(cand_receivers(e)) == 0)
                active_flags(e) = 0;
        });
}

template <typename ExecutionSpace>
void launch_multi_tile_verlet_compact(
    const ExecutionSpace& exec,
    const int n_own,
    const int n_act,
    const Kokkos::View<const int*>& cand_first_neigh,
    const Kokkos::View<const int*>& cand_num_neigh,
    const Kokkos::View<const int*>& cand_sources,
    const Kokkos::View<const int*>& cand_source_types,
    const Kokkos::View<const double*>& temp_xyz,
    const Kokkos::View<const double*>& temp_radii,
    const Kokkos::View<const int*>& active_flags,
    const Kokkos::View<int*>& out_num_neigh,
    const Kokkos::View<int*>& out_first_neigh,
    const Kokkos::View<int*>& out_neigh_indices,
    const Kokkos::View<int*>& out_neigh_types,
    const Kokkos::View<double*>& out_xyz,
    const Kokkos::View<double*>& out_radii,
    int& out_active_edges,
    int& out_owned_edges)
{
    if (n_act <= 0) {
        out_active_edges = 0;
        out_owned_edges = 0;
        return;
    }
    Kokkos::parallel_for(
        "tile-v4 verlet count row active edges",
        Kokkos::RangePolicy<ExecutionSpace>(exec, 0, n_act),
        KOKKOS_LAMBDA(const int r) {
            const int begin = cand_first_neigh(r);
            const int end = begin + cand_num_neigh(r);
            int cnt = 0;
            for (int e = begin; e < end; ++e)
                cnt += active_flags(e);
            out_num_neigh(r) = cnt;
        });
    int total = 0;
    Kokkos::parallel_scan(
        "tile-v4 verlet scan row offsets",
        Kokkos::RangePolicy<ExecutionSpace>(exec, 0, n_act),
        KOKKOS_LAMBDA(const int r, int& running, const bool final_pass) {
            const int d = out_num_neigh(r);
            if (final_pass)
                out_first_neigh(r) = running;
            running += d;
        },
        total);
    out_active_edges = total;
    if (n_own < n_act) {
        int own_total = 0;
        Kokkos::deep_copy(
            exec,
            Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(&own_total),
            Kokkos::subview(out_first_neigh, n_own));
        exec.fence("tile-v4 verlet owned edge count");
        out_owned_edges = own_total;
    } else {
        out_owned_edges = total;
    }
    if (total <= 0)
        return;
    Kokkos::parallel_for(
        "tile-v4 verlet scatter active edges",
        Kokkos::RangePolicy<ExecutionSpace>(exec, 0, n_act),
        KOKKOS_LAMBDA(const int r) {
            const int begin = cand_first_neigh(r);
            const int end = begin + cand_num_neigh(r);
            int dst = out_first_neigh(r);
            for (int e = begin; e < end; ++e) {
                if (active_flags(e) != 0) {
                    out_neigh_indices(dst) = cand_sources(e);
                    out_neigh_types(dst) = cand_source_types(e);
                    out_xyz(3 * dst) = temp_xyz(3 * e);
                    out_xyz(3 * dst + 1) = temp_xyz(3 * e + 1);
                    out_xyz(3 * dst + 2) = temp_xyz(3 * e + 2);
                    out_radii(dst) = temp_radii(e);
                    ++dst;
                }
            }
        });
}

template <
    typename ExecutionSpace,
    typename DstEView,
    typename LrEView,
    typename DstFView,
    typename LrFView,
    typename DstSView,
    typename LrSView>
void apply_tile_v4_les_barrier_outputs(
    const ExecutionSpace& execution_space,
    const std::size_t num_atoms,
    const double volume,
    const DstEView& dst_e,
    const LrEView& lr_e,
    const DstFView& dst_f,
    const LrFView& lr_f,
    const DstSView& dst_s,
    const LrSView& lr_s)
{
    Kokkos::parallel_for(
        "tile-v4 LES compose atomic energies",
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(
            execution_space, 0, num_atoms),
        KOKKOS_LAMBDA(const std::size_t atom) {
            dst_e(atom) += lr_e(atom);
        });
    Kokkos::parallel_for(
        "tile-v4 LES seed explicit forces",
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(
            execution_space, 0, 3 * num_atoms),
        KOKKOS_LAMBDA(const std::size_t idx) {
            dst_f(idx) = lr_f(idx);
        });
    if (volume > 0.0) {
        Kokkos::parallel_for(
            "tile-v4 LES seed explicit stress",
            Kokkos::RangePolicy<ExecutionSpace>(execution_space, 0, 9),
            KOKKOS_LAMBDA(const int c) {
                dst_s(c) = lr_s(c) / volume;
            });
    }
}

template <typename T>
void ensure_dev_storage(
    const Kokkos::DefaultExecutionSpace& execution_space,
    Kokkos::View<T*>& storage,
    const std::size_t needed,
    const bool strict_budget,
    const char* label)
{
    if (needed == 0 || storage.extent(0) >= needed)
        return;
    if (storage.extent(0) > 0)
        execution_space.fence("tile-v4 grow device storage");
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
    const Kokkos::DefaultExecutionSpace& execution_space,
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
    ensure_dev_storage(execution_space, dev_storage, n, strict_budget, dev_label);
    ensure_pinned_storage(pinned_storage, n, strict_budget, pin_label);
    std::memcpy(pinned_storage.data(), src_data, n * sizeof(T));
    target_view = Kokkos::subview(dev_storage, Kokkos::make_pair(std::size_t(0), n));
    Kokkos::deep_copy(
        execution_space,
        target_view,
        Kokkos::subview(pinned_storage, Kokkos::make_pair(std::size_t(0), n)));
}

std::size_t checked_tile_v4_mul(const std::size_t a, const std::size_t b)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("tile-v4 workspace byte calculation overflowed.");
    return a * b;
}

std::size_t checked_tile_v4_add(const std::size_t a, const std::size_t b)
{
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::length_error("tile-v4 workspace byte calculation overflowed.");
    return a + b;
}

struct ScopedProducerThread {
    std::thread worker;
    std::exception_ptr error;

    void join()
    {
        if (worker.joinable())
            worker.join();
        if (error) {
            auto e = error;
            error = nullptr;
            std::rethrow_exception(e);
        }
    }

    ~ScopedProducerThread()
    {
        if (worker.joinable())
            worker.join();
    }
};

} // namespace

template <typename Precision>
struct MACEKokkos<Precision>::TileV4RuntimeState {
    // Persistent O(N) system outputs and positions/cell on device.
    Kokkos::View<double*> global_node_energies;
    Kokkos::View<double*> global_atom_forces;
    Kokkos::View<double*> global_stress;
    Kokkos::View<double*> global_field_adj;
    Kokkos::View<double*> tile_field_adj;
    Kokkos::View<double*> global_becs;
    Kokkos::View<double*> device_field_vectors;
    Kokkos::View<double*> global_positions;
    Kokkos::View<double*> global_cell;

    // Persistent high-water tile-sized device storage (exposed via exact-extent
    // subviews so steady-state tiles incur zero device allocations).
    Kokkos::View<int*> storage_node_types;
    Kokkos::View<int*> storage_feature_types;
    Kokkos::View<int*> storage_num_neigh;
    Kokkos::View<int*> storage_first_neigh;
    Kokkos::View<int*> storage_neigh_indices;
    Kokkos::View<int*> storage_neigh_types;
    Kokkos::View<int*> storage_identity_indices;
    std::size_t identity_indices_filled = 0;
    Kokkos::View<double*> storage_xyz;
    Kokkos::View<double*> storage_radii;
    Kokkos::View<int*> storage_local_to_global;
    Kokkos::View<int*> storage_edge_shifts;
    Kokkos::View<int*> storage_edge_receivers;
    Kokkos::View<double*> storage_alchemical_node_weights;
    Kokkos::View<double*> storage_alchemical_edge_weights;
    Kokkos::View<double*> tile_les_q1;
    Kokkos::View<double*> tile_les_q2;

    // Double-buffered pinned host staging for non-blocking async H2D uploads.
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_node_types[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_feature_types[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_num_neigh[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_first_neigh[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_neigh_indices[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_neigh_types[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_local_to_global[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_xyz[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_radii[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_edge_shifts[2];
    Kokkos::View<int*, Kokkos::SharedHostPinnedSpace> pin_edge_receivers[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_alchemical_node_weights[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_alchemical_edge_weights[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_positions[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_cell[2];
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_field_vectors;

    // Pinned host staging for 1-fence D2H result readback.
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_energies;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_forces;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_stress;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_field_adj;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> pin_out_becs;

    // Lightweight GPU events per staging slot so double-buffered H2D reuse
    // synchronizes only on the completed H2D copy of slot (t - 2) rather than
    // stalling the entire device stream.
    bool h2d_event_pending[2] = {false, false};
#if defined(KOKKOS_ENABLE_HIP)
    hipEvent_t h2d_events[2] = {nullptr, nullptr};
#elif defined(KOKKOS_ENABLE_CUDA)
    cudaEvent_t h2d_events[2] = {nullptr, nullptr};
#endif

    // Reusable host cell-list, partition, device spatial search, and tile buffers.
    symmetrix::spatial_tiles::SpatialCellList cell_list;
    symmetrix::spatial_tiles::SpatialTilePartition partition;
    symmetrix::spatial_tiles::KokkosSpatialTileSearch device_search;
    symmetrix::spatial_tiles::SpatialTileGraph phys_tile_buf[2];
    symmetrix::spatial_tiles::SpatialTileGraph tile_buf[2];
    symmetrix::spatial_tiles::SpatialTileBuilderScratch tile_scratch[2];
    std::vector<std::int32_t> owned_offsets_host;
    std::vector<int> unique_species_scratch;
    std::vector<std::uint8_t> species_seen_scratch;
    std::size_t row_to_node_initialized = 0;

    // Device-resident Verlet-skin scratch for multi-tile compaction.
    Kokkos::View<double*> verlet_temp_xyz;
    Kokkos::View<double*> verlet_temp_radii;
    Kokkos::View<int*> verlet_active_flags;
    Kokkos::View<int*> verlet_halo_needed;

    struct CachedVerletTile {
        int num_owned = 0;
        int num_active = 0;
        int num_features = 0;
        int num_owned_edges = 0;
        int num_total_edges = 0;
        std::vector<int> row_group_offsets;
        std::vector<int> row_group_types;
        std::vector<int> tile_node_types;
        Kokkos::View<int*> d_local_to_global;
        Kokkos::View<int*> d_node_types;
        Kokkos::View<int*> d_feature_types;
        Kokkos::View<int*> d_cand_first_neigh;
        Kokkos::View<int*> d_cand_num_neigh;
        Kokkos::View<int*> d_cand_receivers;
        Kokkos::View<int*> d_cand_sources;
        Kokkos::View<int*> d_cand_source_types;
        Kokkos::View<int*> d_cand_shifts;
    };

    struct MultiTileVerletCache {
        bool valid = false;
        std::size_t num_atoms = 0;
        int num_interactions = 0;
        std::int64_t tile_atoms = 0;
        double skin = 0.0;
        std::array<double, 9> ref_cell{};
        std::array<int, 3> ref_pbc{0, 0, 0};
        std::vector<double> ref_positions;
        std::vector<int> ref_types;
        std::vector<CachedVerletTile> tiles;

        void clear()
        {
            valid = false;
            tiles.clear();
            ref_positions.clear();
            ref_types.clear();
        }
    } multi_tile_cache;

    // Exact Verlet-skin topology cache for single-tile (B >= N) evaluations.
    // When valid and max atom displacement < skin/2, skips CPU cell-list build,
    // tile construction, and CSR H2D uploads, refreshing only tile xyz/radii
    // on-device from the newly uploaded global positions.
    struct SingleTileCache {
        bool valid = false;
        bool alchemical_active = false;
        std::size_t num_atoms = 0;
        int num_interactions = 0;
        double skin = 0.0;
        int num_owned = 0;
        int num_active = 0;
        int num_features = 0;
        int num_owned_edges = 0;
        int num_total_edges = 0;
        std::array<double, 9> ref_cell{};
        std::array<int, 3> ref_pbc{0, 0, 0};
        std::vector<double> ref_positions;
        std::vector<int> ref_types;
        std::vector<int> ref_atom_virtual_offsets;
        std::vector<int> ref_virtual_types;
        std::vector<int> ref_virtual_slots;
        std::vector<double> ref_slot_weights;
        std::vector<int> row_group_offsets;
        std::vector<int> row_group_types;
        std::vector<int> tile_node_types;
        std::vector<int> tile_first_neigh;
    } single_tile_cache;

    TileV4RuntimeState()
    {
#if defined(KOKKOS_ENABLE_HIP)
        for (int s = 0; s < 2; ++s) {
            if (hipEventCreateWithFlags(&h2d_events[s], hipEventDisableTiming) != hipSuccess)
                h2d_events[s] = nullptr;
        }
#elif defined(KOKKOS_ENABLE_CUDA)
        for (int s = 0; s < 2; ++s) {
            if (cudaEventCreateWithFlags(&h2d_events[s], cudaEventDisableTiming) != cudaSuccess)
                h2d_events[s] = nullptr;
        }
#endif
    }

    ~TileV4RuntimeState()
    {
#if defined(KOKKOS_ENABLE_HIP)
        for (int s = 0; s < 2; ++s) {
            if (h2d_events[s] != nullptr)
                (void)hipEventDestroy(h2d_events[s]);
        }
#elif defined(KOKKOS_ENABLE_CUDA)
        for (int s = 0; s < 2; ++s) {
            if (h2d_events[s] != nullptr)
                (void)cudaEventDestroy(h2d_events[s]);
        }
#endif
    }

    void wait_staging_slot(
        const Kokkos::DefaultExecutionSpace& execution_space,
        const std::size_t slot)
    {
        if (!h2d_event_pending[slot])
            return;
#if defined(KOKKOS_ENABLE_HIP)
        if (h2d_events[slot] != nullptr) {
            (void)hipEventSynchronize(h2d_events[slot]);
        } else {
            execution_space.fence("tile-v4 staging slot fallback");
        }
#elif defined(KOKKOS_ENABLE_CUDA)
        if (h2d_events[slot] != nullptr) {
            (void)cudaEventSynchronize(h2d_events[slot]);
        } else {
            execution_space.fence("tile-v4 staging slot fallback");
        }
#else
        (void)execution_space;
#endif
        h2d_event_pending[slot] = false;
    }

    void record_staging_slot(
        const Kokkos::DefaultExecutionSpace& execution_space,
        const std::size_t slot)
    {
#if defined(KOKKOS_ENABLE_HIP)
        if (h2d_events[slot] != nullptr)
            (void)hipEventRecord(h2d_events[slot], execution_space.hip_stream());
        h2d_event_pending[slot] = true;
#elif defined(KOKKOS_ENABLE_CUDA)
        if (h2d_events[slot] != nullptr)
            (void)cudaEventRecord(h2d_events[slot], execution_space.cuda_stream());
        h2d_event_pending[slot] = true;
#else
        (void)execution_space;
        (void)slot;
#endif
    }

    void clear_pending_events() noexcept
    {
        h2d_event_pending[0] = false;
        h2d_event_pending[1] = false;
    }

    void release_tile_storage()
    {
        storage_node_types = {};
        storage_feature_types = {};
        storage_num_neigh = {};
        storage_first_neigh = {};
        storage_neigh_indices = {};
        storage_neigh_types = {};
        storage_identity_indices = {};
        identity_indices_filled = 0;
        storage_xyz = {};
        storage_radii = {};
        storage_local_to_global = {};
        storage_edge_shifts = {};
        storage_edge_receivers = {};
        storage_alchemical_node_weights = {};
        storage_alchemical_edge_weights = {};
        global_field_adj = {};
        tile_field_adj = {};
        global_becs = {};
        device_field_vectors = {};
        tile_les_q1 = {};
        tile_les_q2 = {};
        for (int s = 0; s < 2; ++s) {
            pin_node_types[s] = {};
            pin_feature_types[s] = {};
            pin_num_neigh[s] = {};
            pin_first_neigh[s] = {};
            pin_neigh_indices[s] = {};
            pin_neigh_types[s] = {};
            pin_local_to_global[s] = {};
            pin_xyz[s] = {};
            pin_radii[s] = {};
            pin_edge_shifts[s] = {};
            pin_edge_receivers[s] = {};
            pin_alchemical_node_weights[s] = {};
            pin_alchemical_edge_weights[s] = {};
        }
        pin_field_vectors = {};
        pin_out_field_adj = {};
        pin_out_becs = {};
        verlet_temp_xyz = {};
        verlet_temp_radii = {};
        verlet_active_flags = {};
        verlet_halo_needed = {};
        device_search.release();
        multi_tile_cache.clear();
        row_to_node_initialized = 0;
        single_tile_cache.valid = false;
    }

    bool multi_tile_cache_matches(
        const std::span<const double> positions,
        const std::span<const int> node_types_in,
        const std::span<const double> cell,
        const std::span<const int> pbc,
        const int num_interactions,
        const std::int64_t requested_tile_atoms,
        const double requested_skin) const noexcept
    {
        const auto& c = multi_tile_cache;
        if (!c.valid || c.tiles.empty()
            || c.num_atoms != node_types_in.size()
            || c.num_interactions != num_interactions
            || c.tile_atoms != requested_tile_atoms
            || c.skin != requested_skin
            || !(c.skin > 0.0)
            || positions.size() != 3u * c.num_atoms
            || cell.size() != 9 || pbc.size() != 3)
            return false;
        for (int i = 0; i < 3; ++i)
            if ((pbc[i] != 0 ? 1 : 0) != c.ref_pbc[i])
                return false;
        for (int i = 0; i < 9; ++i)
            if (cell[i] != c.ref_cell[i])
                return false;
        if (c.num_atoms > 0
            && std::memcmp(
                node_types_in.data(), c.ref_types.data(),
                c.num_atoms * sizeof(int)) != 0)
            return false;
        const double half_skin = 0.5 * c.skin - 1.0e-12;
        if (!(half_skin > 0.0))
            return false;
        const double half_skin_sq = half_skin * half_skin;
        const double* const pos = positions.data();
        const double* const ref = c.ref_positions.data();
        for (std::size_t i = 0; i < c.num_atoms; ++i) {
            const std::size_t i3 = 3u * i;
            const double dx = pos[i3] - ref[i3];
            const double dy = pos[i3 + 1] - ref[i3 + 1];
            const double dz = pos[i3 + 2] - ref[i3 + 2];
            if (dx * dx + dy * dy + dz * dz >= half_skin_sq)
                return false;
        }
        return true;
    }

    bool single_tile_cache_matches(
        const std::span<const double> positions,
        const std::span<const int> node_types_in,
        const std::span<const double> cell,
        const std::span<const int> pbc,
        const int num_interactions,
        const symmetrix::spatial_tiles::TileAlchemicalDescriptor& alchemical = {}) const noexcept
    {
        const auto& c = single_tile_cache;
        if (!c.valid || c.num_atoms != node_types_in.size()
            || c.num_interactions != num_interactions
            || c.alchemical_active != alchemical.active()
            || !(c.skin > 0.0)
            || positions.size() != 3 * c.num_atoms
            || cell.size() != 9 || pbc.size() != 3)
            return false;
        if (c.alchemical_active) {
            if (c.ref_atom_virtual_offsets.size() != alchemical.atom_virtual_offsets.size()
                || c.ref_virtual_types.size() != alchemical.virtual_types.size()
                || c.ref_virtual_slots.size() != alchemical.virtual_slots.size()
                || c.ref_slot_weights.size() != alchemical.slot_weights.size())
                return false;
            if (!alchemical.atom_virtual_offsets.empty()
                && std::memcmp(
                    alchemical.atom_virtual_offsets.data(),
                    c.ref_atom_virtual_offsets.data(),
                    alchemical.atom_virtual_offsets.size() * sizeof(int)) != 0)
                return false;
            if (!alchemical.virtual_types.empty()
                && std::memcmp(
                    alchemical.virtual_types.data(),
                    c.ref_virtual_types.data(),
                    alchemical.virtual_types.size() * sizeof(int)) != 0)
                return false;
            if (!alchemical.virtual_slots.empty()
                && std::memcmp(
                    alchemical.virtual_slots.data(),
                    c.ref_virtual_slots.data(),
                    alchemical.virtual_slots.size() * sizeof(int)) != 0)
                return false;
            for (std::size_t s = 0; s < alchemical.slot_weights.size(); ++s)
                if (alchemical.slot_weights[s] != c.ref_slot_weights[s])
                    return false;
        }
        for (int i = 0; i < 3; ++i)
            if ((pbc[i] != 0 ? 1 : 0) != c.ref_pbc[i])
                return false;
        for (int i = 0; i < 9; ++i)
            if (cell[i] != c.ref_cell[i])
                return false;
        if (c.num_atoms > 0
            && std::memcmp(
                node_types_in.data(), c.ref_types.data(),
                c.num_atoms * sizeof(int)) != 0)
            return false;
        const double half_skin = 0.5 * c.skin - 1.0e-12;
        if (!(half_skin > 0.0))
            return false;
        const double half_skin_sq = half_skin * half_skin;
        const double* const pos = positions.data();
        const double* const ref = c.ref_positions.data();
        const std::size_t n = c.num_atoms;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t i3 = 3 * i;
            const double px = pos[i3];
            const double py = pos[i3 + 1];
            const double pz = pos[i3 + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz))
                return false;
            const double dx = px - ref[i3];
            const double dy = py - ref[i3 + 1];
            const double dz = pz - ref[i3 + 2];
            if (dx * dx + dy * dy + dz * dz >= half_skin_sq)
                return false;
        }
        return true;
    }
};

template <typename Precision>
typename MACEKokkos<Precision>::TileV4RuntimeState&
MACEKokkos<Precision>::ensure_tile_v4_state()
{
    if (!tile_v4_state)
        tile_v4_state = std::make_shared<TileV4RuntimeState>();
    return *tile_v4_state;
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_tile_v4_active_types(
    const std::span<const int> node_types_in)
{
    auto& state = ensure_tile_v4_state();
    const std::size_t num_species = atomic_numbers_host.size();
    state.species_seen_scratch.assign(num_species, 0);
    std::uint8_t* const seen = state.species_seen_scratch.data();
    const int* const types = node_types_in.data();
    const std::size_t n = node_types_in.size();
    for (std::size_t i = 0; i < n; ++i) {
        const int sp = types[i];
        if (sp < 0 || static_cast<std::size_t>(sp) >= num_species)
            throw std::invalid_argument(
                "tile-v4 node_types contains an out-of-range species index.");
        seen[static_cast<std::size_t>(sp)] = 1;
    }
    state.unique_species_scratch.clear();
    for (std::size_t sp = 0; sp < num_species; ++sp) {
        if (seen[sp])
            state.unique_species_scratch.push_back(static_cast<int>(sp));
    }
    if (state.unique_species_scratch == active_types
        && (!uses_prepared_execution(streamed_edges) || factorized_ready))
        return;
    prepare_active_types(state.unique_species_scratch);
}

template <typename Precision>
void MACEKokkos<Precision>::set_tile_v4_options(
    const bool enabled,
    const std::int64_t tile_atoms,
    const std::size_t memory_budget_bytes,
    const double neighbor_skin)
{
    if (!std::isfinite(neighbor_skin) || neighbor_skin < 0.0)
        throw std::invalid_argument(
            "tile-v4 neighbor_skin must be finite and non-negative.");
    if (tile_atoms < 0)
        throw std::invalid_argument(
            "tile-v4 tile_atoms must be non-negative (0 selects automatic planning).");
    if (!enabled && (tile_atoms != 0 || memory_budget_bytes != 0))
        throw std::invalid_argument(
            "tile-v4 tile_atoms and memory_budget_bytes require tile_mode='tile-v4'.");
    tile_v4_plan_active = enabled;
    tile_v4_tile_atoms_request = tile_atoms;
    tile_v4_memory_budget_bytes = memory_budget_bytes;
    tile_v4_neighbor_skin = neighbor_skin;
    if (enabled && direct_foundation_pipeline_enabled)
        foundation_pipeline_plan_id = "foundation-pipeline-v4-tiled";
}

template <typename Precision>
void MACEKokkos<Precision>::validate_tile_v4_admission(
    const bool allow_les,
    const double volume,
    const std::span<const int> pbc,
    const bool alchemical_active) const
{
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (!std::is_same_v<Precision, float>) {
        (void)allow_les;
        (void)volume;
        (void)pbc;
        (void)alchemical_active;
        throw std::invalid_argument(
            "tile-v4 staged MH0 execution supports float32 only on HIP targets.");
    }
#endif
    if (!direct_foundation_pipeline_enabled || !foundation_pipeline_ready())
        throw std::invalid_argument(
            "tile-v4 requires an admitted MH0 staged foundation pipeline "
            "(execution_pipeline='staged').");
    if (num_interactions != 1 && num_interactions != 2)
        throw std::invalid_argument(
            "tile-v4 serves one- and two-layer MH0 models only.");
    if (has_field_coupling) {
        if (allow_les)
            throw std::invalid_argument(
                "tile-v4 MACELES does not support field-coupled models.");
        if (!std::is_same_v<Precision, float>)
            throw std::invalid_argument(
                "tile-v4 staged MACEField supports float32 only.");
        if (num_interactions != 2 || !h1_affine_pre_linear_up())
            throw std::invalid_argument(
                "tile-v4 MACEField requires a two-layer pre-linear-up field-coupled model.");
    }
    if (has_les_section && !allow_les)
        throw std::invalid_argument(
            "MACELES models require the barrier-partitioned tile-v4 LES entry "
            "(compute_tile_v4_les_evaluation).");
    if (!has_les_section && allow_les)
        throw std::invalid_argument(
            "compute_tile_v4_les_evaluation requires a MACELES model.");
    if (allow_les && num_interactions != 2)
        throw std::invalid_argument(
            "tile-v4 MACELES requires a two-layer MACELES model.");
    if (allow_les && !std::is_same_v<Precision, float>)
        throw std::invalid_argument(
            "tile-v4 staged MACELES supports float32 only.");
    if (alchemical_active) {
        if (allow_les || has_les_section)
            throw std::invalid_argument(
                "tile-v4 does not support alchemical weight mixing on MACELES models.");
        if (num_interactions != 2)
            throw std::invalid_argument(
                "tile-v4 alchemical weight mixing requires a two-layer MH0 model.");
        if (first_interaction_residual)
            throw std::invalid_argument(
                "tile-v4 alchemical weight mixing does not support first_interaction_residual.");
        if (!has_field_coupling && h1_affine_pre_linear_up())
            throw std::invalid_argument(
                "tile-v4 alchemical weight mixing does not support non-field pre-linear-up H1 models.");
    } else if (alchemical_weights_active()) {
        throw std::invalid_argument(
            "tile-v4 requires alchemical descriptors to be supplied via "
            "TileV4EvaluationOptions rather than pre-bound whole-graph weights.");
    }
    if (execution_parameter_gradients_enabled)
        throw std::invalid_argument(
            "tile-v4 refuses execution parameter gradients.");
    if (factorized_observer_enabled)
        throw std::invalid_argument(
            "tile-v4 refuses execution observers.");
    if (foundation_pipeline_deterministic_variant_loaded())
        throw std::invalid_argument(
            "tile-v4 refuses execution_deterministic=True (tile force folds "
            "accumulate through atomics).");
    if (allow_les && use_foundation_adjoint_reuse())
        throw std::invalid_argument(
            "tile-v4 MACELES requires full-retention-v1; pin "
            "execution_mh0_state_policy to 'full-retention-v1'.");
    if (pbc.size() != 3)
        throw std::invalid_argument("tile-v4 pbc must contain 3 entries.");
    const bool all_pbc = (pbc[0] != 0) && (pbc[1] != 0) && (pbc[2] != 0);
    if (!std::isfinite(volume) || volume < 0.0)
        throw std::invalid_argument(
            "tile-v4 requires a finite non-negative cell volume.");
    if (all_pbc && !(volume > 0.0))
        throw std::invalid_argument(
            "tile-v4 requires a positive cell volume for periodic systems.");
}

template <typename Precision>
void MACEKokkos<Precision>::reset_foundation_workspace_for_tile_v4()
{
    // Release any previous graph-sized slabs so tile-v4's peak memory is
    // strictly bounded by the tile size W(B) rather than an earlier untiled run
    // or a larger earlier tile size.
    factorized_execution_space.fence("tile-v4 workspace reset");
    foundation_pipeline_phi0 = {};
    foundation_pipeline_a0 = {};
    foundation_pipeline_m0 = {};
    foundation_pipeline_h1 = {};
    foundation_pipeline_phi1 = {};
    foundation_pipeline_a1 = {};
    foundation_pipeline_m1 = {};
    foundation_pipeline_phi0_adj = {};
    foundation_pipeline_a0_adj = {};
    foundation_pipeline_m0_adj = {};
    foundation_pipeline_h1_adj = {};
    foundation_pipeline_phi1_adj = {};
    foundation_pipeline_a1_adj = {};
    foundation_pipeline_m1_adj = {};
    foundation_pipeline_m0_scalar_adj = {};
    foundation_pipeline_m0_scalar_adj_carry = {};
    foundation_pipeline_h1_pre_linear_up = {};
    foundation_pipeline_h1_pre_adj = {};
    foundation_pipeline_h1_pre_field = {};
    foundation_pipeline_h1_pre_product_adj = {};
    foundation_pipeline_field_z = {};
    foundation_pipeline_field_adj_z = {};
    foundation_pipeline_field_adjoint_partial = {};
    foundation_pipeline_field_row_adj = {};
    foundation_pipeline_node_weights = {};
    foundation_pipeline_edge_weights = {};
    foundation_pipeline_density_dot0 = {};
    foundation_pipeline_density_dot1 = {};
    foundation_pipeline_inverse_density0 = {};
    foundation_pipeline_inverse_density1 = {};
    foundation_pipeline_receiver_offsets = {};
    foundation_pipeline_neighbor_offsets = {};
    foundation_pipeline_active_counts = {};
    foundation_pipeline_active_neigh_indices = {};
    foundation_pipeline_source_rows = {};
    foundation_pipeline_packed_edge_receivers = {};
    foundation_pipeline_pair_types = {};
    foundation_pipeline_original_edges = {};
    foundation_pipeline_geometry = {};
    foundation_pipeline_r0_spline_intervals = {};
    foundation_pipeline_r0_spline_coordinates = {};
    foundation_pipeline_r1_spline_intervals = {};
    foundation_pipeline_r1_spline_coordinates = {};
    foundation_pipeline_directed_forces = {};
    foundation_pipeline_row_to_node = {};
    foundation_pipeline_node_to_row = {};
    node_energies = {};
    node_energies_storage = {};
    node_forces = {};
    node_forces_storage = {};
    foundation_pipeline_workspace_capacity_nodes = 0;
    foundation_pipeline_workspace_capacity_edges = 0;
    foundation_pipeline_workspace_rows_high_water = 0;
    foundation_pipeline_workspace_edges_high_water = 0;
    foundation_pipeline_tile_row_capacity = 0;
    foundation_pipeline_tile_edge_capacity = 0;
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_stream_offsets_generation = 0;
    foundation_pipeline_graph_offsets_host.clear();
    if (tile_v4_state)
        tile_v4_state->release_tile_storage();
    tile_v4_workspace_owned = false;
    tile_v4_workspace_tile_atoms = 0;
    tile_v4_workspace_budget = 0;
}

template <typename Precision>
bool MACEKokkos<Precision>::maybe_reset_tile_v4_workspace(
    const std::int64_t resolved_tile_atoms,
    const std::size_t memory_budget_bytes)
{
    const bool reuse = use_foundation_adjoint_reuse();
    const bool need_reset = !tile_v4_workspace_owned
        || (resolved_tile_atoms < tile_v4_workspace_tile_atoms)
        || (memory_budget_bytes != 0
            && (tile_v4_workspace_budget == 0
                || memory_budget_bytes < tile_v4_workspace_budget))
        || (reuse != tile_v4_workspace_reuse_adjoints);
    if (need_reset)
        reset_foundation_workspace_for_tile_v4();
    tile_v4_workspace_owned = true;
    tile_v4_workspace_tile_atoms = std::max(
        tile_v4_workspace_tile_atoms, resolved_tile_atoms);
    tile_v4_workspace_budget = memory_budget_bytes;
    tile_v4_workspace_reuse_adjoints = reuse;
    return need_reset;
}

template <typename Precision>
std::array<std::size_t, 2>
MACEKokkos<Precision>::tile_v4_per_unit_workspace_bytes() const
{
    const std::size_t scalar = sizeof(Precision);
    const std::size_t active = static_cast<std::size_t>(std::max(num_active_types, 1));
    const std::size_t ch = static_cast<std::size_t>(foundation_stage_topology.channels);
    const std::size_t edge_harm = static_cast<std::size_t>(foundation_stage_topology.edge_harmonics);
    const std::size_t r0_basis = static_cast<std::size_t>(foundation_stage_topology.r0_basis);
    const std::size_t hidden = static_cast<std::size_t>(std::max(num_LM, 1));
    const std::size_t phi1_comp = foundation_pipeline_phi_components_per_node;
    const bool reuse = use_foundation_adjoint_reuse();
    const std::size_t pair_mult = reuse ? 1u : 2u;

    // Primal (+ non-aliased adjoint) neural slabs per active node.
    std::size_t floats_per_node = 0;
    floats_per_node = checked_tile_v4_add(floats_per_node,
        checked_tile_v4_mul(pair_mult, checked_tile_v4_mul(edge_harm, checked_tile_v4_mul(active, r0_basis)))); // phi0 (+ adj)
    floats_per_node = checked_tile_v4_add(floats_per_node,
        checked_tile_v4_mul(pair_mult, checked_tile_v4_mul(edge_harm, ch))); // a0 (+ adj)
    floats_per_node = checked_tile_v4_add(floats_per_node,
        checked_tile_v4_mul(pair_mult, checked_tile_v4_mul(hidden, ch))); // m0 (+ adj)
    // In 1-layer reuse, h1_adj stays distinct from h1; in 2-layer reuse, h1_adj
    // aliases m0 and m0_adj aliases h1.
    const std::size_t h1_mult = (num_interactions == 1) ? 2u : pair_mult;
    floats_per_node = checked_tile_v4_add(floats_per_node,
        checked_tile_v4_mul(h1_mult, checked_tile_v4_mul(hidden, ch))); // h1 (+ adj)
    floats_per_node = checked_tile_v4_add(floats_per_node, ch); // m0_scalar_adj
    if (num_interactions == 2) {
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(pair_mult, checked_tile_v4_mul(phi1_comp, ch))); // phi1 (+ adj)
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(pair_mult, checked_tile_v4_mul(edge_harm, ch))); // a1 (+ adj)
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(2u, ch)); // m1 + m1_adj (distinct)
    }
    if (h1_affine_pre_linear_up()) {
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(2u, checked_tile_v4_mul(hidden, ch)));
    }
    if (has_field_coupling) {
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(2u, checked_tile_v4_mul(hidden, ch)));
        const std::size_t field_paths =
            static_cast<std::size_t>(std::max(num_field_paths, 0));
        const std::size_t field_comp =
            static_cast<std::size_t>(std::max(2 * L_max + 1, 1));
        floats_per_node = checked_tile_v4_add(floats_per_node,
            checked_tile_v4_mul(
                2u, checked_tile_v4_mul(field_paths, checked_tile_v4_mul(field_comp, ch))));
    }
    floats_per_node = checked_tile_v4_add(floats_per_node, 4u); // density dots & inverses
    std::size_t bytes_per_node = checked_tile_v4_mul(floats_per_node, scalar);
    bytes_per_node = checked_tile_v4_add(bytes_per_node,
        checked_tile_v4_mul(2u * (active + 1u) + 6u, sizeof(int)));
    bytes_per_node = checked_tile_v4_add(bytes_per_node, sizeof(double));
    if (has_les_section) {
        bytes_per_node = checked_tile_v4_add(bytes_per_node,
            checked_tile_v4_mul(2u * ch + 2u, sizeof(double)));
    }

    std::size_t bytes_per_edge = checked_tile_v4_mul(9u, sizeof(int));
    bytes_per_edge = checked_tile_v4_add(bytes_per_edge,
        checked_tile_v4_mul(9u, scalar));
    bytes_per_edge = checked_tile_v4_add(bytes_per_edge,
        checked_tile_v4_mul(4u, sizeof(double)));
    return {bytes_per_node, bytes_per_edge};
}

template <typename Precision>
std::size_t MACEKokkos<Precision>::tile_v4_current_workspace_bytes() const
{
    // Deduplicate aliased view pointers so reuse-adjoints-v1 reports true
    // allocated VRAM rather than double-counting aliased primal/adjoint pairs.
    const void* seen[96];
    std::size_t seen_count = 0;
    std::size_t total = 0;
    auto add_view = [&](const auto& v, const std::size_t elem_size) {
        const void* ptr = v.data();
        const std::size_t n = v.extent(0);
        if (ptr == nullptr || n == 0)
            return;
        for (std::size_t i = 0; i < seen_count; ++i)
            if (seen[i] == ptr)
                return;
        if (seen_count < 96)
            seen[seen_count++] = ptr;
        total = checked_tile_v4_add(total, checked_tile_v4_mul(n, elem_size));
    };
    add_view(foundation_pipeline_phi0, sizeof(Precision));
    add_view(foundation_pipeline_a0, sizeof(Precision));
    add_view(foundation_pipeline_m0, sizeof(Precision));
    add_view(foundation_pipeline_h1, sizeof(Precision));
    add_view(foundation_pipeline_phi1, sizeof(Precision));
    add_view(foundation_pipeline_a1, sizeof(Precision));
    add_view(foundation_pipeline_m1, sizeof(Precision));
    add_view(foundation_pipeline_phi0_adj, sizeof(Precision));
    add_view(foundation_pipeline_a0_adj, sizeof(Precision));
    add_view(foundation_pipeline_m0_adj, sizeof(Precision));
    add_view(foundation_pipeline_h1_adj, sizeof(Precision));
    add_view(foundation_pipeline_phi1_adj, sizeof(Precision));
    add_view(foundation_pipeline_a1_adj, sizeof(Precision));
    add_view(foundation_pipeline_m1_adj, sizeof(Precision));
    add_view(foundation_pipeline_m0_scalar_adj, sizeof(Precision));
    add_view(foundation_pipeline_m0_scalar_adj_carry, sizeof(Precision));
    add_view(foundation_pipeline_h1_pre_linear_up, sizeof(Precision));
    add_view(foundation_pipeline_h1_pre_adj, sizeof(Precision));
    add_view(foundation_pipeline_h1_pre_field, sizeof(Precision));
    add_view(foundation_pipeline_h1_pre_product_adj, sizeof(Precision));
    add_view(foundation_pipeline_field_z, sizeof(Precision));
    add_view(foundation_pipeline_field_adj_z, sizeof(Precision));
    add_view(foundation_pipeline_field_adjoint_partial, sizeof(double));
    add_view(foundation_pipeline_field_row_adj, sizeof(double));
    add_view(foundation_pipeline_node_weights, sizeof(double));
    add_view(foundation_pipeline_edge_weights, sizeof(double));
    add_view(foundation_pipeline_density_dot0, sizeof(Precision));
    add_view(foundation_pipeline_density_dot1, sizeof(Precision));
    add_view(foundation_pipeline_inverse_density0, sizeof(Precision));
    add_view(foundation_pipeline_inverse_density1, sizeof(Precision));
    add_view(foundation_pipeline_receiver_offsets, sizeof(int));
    add_view(foundation_pipeline_neighbor_offsets, sizeof(int));
    add_view(foundation_pipeline_active_counts, sizeof(int));
    add_view(foundation_pipeline_row_to_node, sizeof(int));
    add_view(foundation_pipeline_node_to_row, sizeof(int));
    add_view(foundation_pipeline_active_neigh_indices, sizeof(int));
    add_view(foundation_pipeline_source_rows, sizeof(int));
    add_view(foundation_pipeline_packed_edge_receivers, sizeof(int));
    add_view(foundation_pipeline_pair_types, sizeof(int));
    add_view(foundation_pipeline_original_edges, sizeof(int));
    add_view(foundation_pipeline_geometry, sizeof(Precision));
    add_view(foundation_pipeline_r0_spline_intervals, sizeof(int));
    add_view(foundation_pipeline_r0_spline_coordinates, sizeof(Precision));
    add_view(foundation_pipeline_r1_spline_intervals, sizeof(int));
    add_view(foundation_pipeline_r1_spline_coordinates, sizeof(Precision));
    add_view(foundation_pipeline_directed_forces, sizeof(Precision));
    return total;
}

template <typename Precision>
void MACEKokkos<Precision>::load_tile_v4_tile_graph(
    const symmetrix::spatial_tiles::SpatialTileGraph& tile,
    const std::size_t staging_slot,
    const bool upload_shifts,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global,
    symmetrix::spatial_tiles::KokkosSpatialTileSearch* const device_search)
{
    auto& state = ensure_tile_v4_state();
    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;
    const std::size_t slot = staging_slot & 1u;
    const bool strict_budget = (tile_v4_workspace_budget > 0);
    const int n_act = tile.num_active;
    const int n_feat = tile.num_features;
    const int n_edges = tile.num_total_edges;
    const std::size_t n_edges_sz = static_cast<std::size_t>(std::max(n_edges, 0));

    // Wait only on this staging slot's prior H2D transfer (slot t - 2).
    state.wait_staging_slot(execution_space, slot);

    upload_pinned_to_subview(
        execution_space, state.storage_node_types, state.pin_node_types[slot],
        execution_prepared_node_types, tile.node_types.data(),
        tile.node_types.size(), strict_budget,
        "tile_v4 tile node types", "tile_v4 pin node types");
    upload_pinned_to_subview(
        execution_space, state.storage_feature_types, state.pin_feature_types[slot],
        execution_prepared_feature_types, tile.feature_types.data(),
        tile.feature_types.size(), strict_budget,
        "tile_v4 tile feature types", "tile_v4 pin feature types");
    upload_pinned_to_subview(
        execution_space, state.storage_num_neigh, state.pin_num_neigh[slot],
        execution_prepared_num_neigh, tile.num_neigh.data(),
        tile.num_neigh.size(), strict_budget,
        "tile_v4 tile num neigh", "tile_v4 pin num neigh");
    upload_pinned_to_subview(
        execution_space, state.storage_first_neigh, state.pin_first_neigh[slot],
        streamed_first_neigh, tile.first_neigh.data(),
        tile.first_neigh.size(), strict_budget,
        "tile_v4 tile first neigh", "tile_v4 pin first neigh");
    upload_pinned_to_subview(
        execution_space, state.storage_local_to_global, state.pin_local_to_global[slot],
        tile_local_to_global, tile.local_to_global.data(),
        tile.local_to_global.size(), strict_budget,
        "tile_v4 tile local to global", "tile_v4 pin local to global");

    const bool use_device_edges = (device_search != nullptr) && tile.neigh_indices.empty();
    if (use_device_edges) {
        device_search->materialize_tile_edges(
            execution_space, tile_local_to_global, n_edges_sz, strict_budget,
            state.storage_neigh_indices, state.storage_neigh_types,
            execution_prepared_neigh_indices, execution_prepared_neigh_types,
            tile_xyz, tile_radii);
        if (upload_shifts && tile.has_shifts && n_edges_sz > 0) {
            ensure_dev_storage(
                execution_space, state.storage_edge_shifts, 3u * n_edges_sz,
                strict_budget, "tile_v4 tile shifts");
            ensure_dev_storage(
                execution_space, state.storage_edge_receivers, n_edges_sz,
                strict_budget, "tile_v4 tile edge receivers");
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    state.storage_edge_shifts,
                    Kokkos::make_pair(std::size_t(0), 3u * n_edges_sz)),
                device_search->edge_shifts_view(n_edges_sz));
            Kokkos::deep_copy(
                execution_space,
                Kokkos::subview(
                    state.storage_edge_receivers,
                    Kokkos::make_pair(std::size_t(0), n_edges_sz)),
                device_search->edge_receivers_view(n_edges_sz));
        }
    } else {
        upload_pinned_to_subview(
            execution_space, state.storage_neigh_indices, state.pin_neigh_indices[slot],
            execution_prepared_neigh_indices, tile.neigh_indices.data(),
            tile.neigh_indices.size(), strict_budget,
            "tile_v4 tile neigh indices", "tile_v4 pin neigh indices");
        upload_pinned_to_subview(
            execution_space, state.storage_neigh_types, state.pin_neigh_types[slot],
            execution_prepared_neigh_types, tile.neigh_types.data(),
            tile.neigh_types.size(), strict_budget,
            "tile_v4 tile neigh types", "tile_v4 pin neigh types");
        upload_pinned_to_subview(
            execution_space, state.storage_xyz, state.pin_xyz[slot],
            tile_xyz, tile.xyz.data(), tile.xyz.size(), strict_budget,
            "tile_v4 tile xyz", "tile_v4 pin xyz");
        upload_pinned_to_subview(
            execution_space, state.storage_radii, state.pin_radii[slot],
            tile_radii, tile.radii.data(), tile.radii.size(), strict_budget,
            "tile_v4 tile radii", "tile_v4 pin radii");
        if (upload_shifts && tile.has_shifts) {
            Kokkos::View<int*> shifts_sub;
            Kokkos::View<int*> recs_sub;
            upload_pinned_to_subview(
                execution_space, state.storage_edge_shifts, state.pin_edge_shifts[slot],
                shifts_sub, tile.edge_shifts.data(), tile.edge_shifts.size(),
                strict_budget, "tile_v4 tile shifts", "tile_v4 pin shifts");
            upload_pinned_to_subview(
                execution_space, state.storage_edge_receivers, state.pin_edge_receivers[slot],
                recs_sub, tile.edge_receivers.data(), tile.edge_receivers.size(),
                strict_budget, "tile_v4 tile edge receivers", "tile_v4 pin edge receivers");
        }
    }
    const bool tile_alchemical = !tile.node_weights.empty();
    if (tile_alchemical) {
        upload_pinned_to_subview(
            execution_space, state.storage_alchemical_node_weights,
            state.pin_alchemical_node_weights[slot], alchemical_node_weights,
            tile.node_weights.data(), tile.node_weights.size(),
            strict_budget, "tile_v4 tile alchemical node weights",
            "tile_v4 pin alchemical node weights");
        upload_pinned_to_subview(
            execution_space, state.storage_alchemical_edge_weights,
            state.pin_alchemical_edge_weights[slot], alchemical_edge_weights,
            tile.edge_weights.data(), tile.edge_weights.size(),
            strict_budget, "tile_v4 tile alchemical edge weights",
            "tile_v4 pin alchemical edge weights");
    } else {
        alchemical_node_weights = {};
        alchemical_edge_weights = {};
    }
    state.record_staging_slot(execution_space, slot);

    // Maintain device-side identity indices [0, n_act) with zero H2D transfer.
    const std::size_t n_act_sz = static_cast<std::size_t>(n_act);
    if (state.storage_identity_indices.extent(0) < n_act_sz) {
        ensure_dev_storage(
            execution_space, state.storage_identity_indices, n_act_sz,
            strict_budget, "tile_v4 identity indices");
        state.identity_indices_filled = 0;
    }
    if (state.identity_indices_filled < state.storage_identity_indices.extent(0)) {
        const auto id_view = state.storage_identity_indices;
        const std::size_t fill_begin = state.identity_indices_filled;
        const std::size_t fill_end = id_view.extent(0);
        Kokkos::parallel_for(
            "tile-v4 init identity indices",
            Kokkos::RangePolicy<execution_space_type, Kokkos::IndexType<std::size_t>>(
                execution_space, fill_begin, fill_end),
            KOKKOS_LAMBDA(const std::size_t idx) {
                id_view(idx) = static_cast<int>(idx);
            });
        state.identity_indices_filled = fill_end;
    }
    if (n_act_sz > 0)
        execution_prepared_receiver_feature_indices = Kokkos::subview(
            state.storage_identity_indices,
            Kokkos::make_pair(std::size_t(0), n_act_sz));
    else
        execution_prepared_receiver_feature_indices = Kokkos::View<int*>();

    execution_prepared_node_types_host = tile.node_types;
    if (execution_prepared_receiver_feature_indices_host.size() != n_act_sz) {
        execution_prepared_receiver_feature_indices_host.resize(n_act_sz);
        std::iota(
            execution_prepared_receiver_feature_indices_host.begin(),
            execution_prepared_receiver_feature_indices_host.end(), 0);
    }
    execution_prepared_num_feature_nodes = n_feat;
    execution_prepared_owned_receivers = n_act;
    factorized_prepared_graph_staged_tiled = false;
    foundation_pipeline_positions_geometry_generation = 0;

    factorized_graph_generation_counter += 1;
    if (factorized_graph_generation_counter == 0)
        factorized_graph_generation_counter = 1;
    factorized_prepared_graph_generation =
        factorized_graph_generation_counter;
    factorized_schedule_dirty = false;
    foundation_pipeline_graph_generation = factorized_prepared_graph_generation;

    // Pre-size and populate 2-segment row maps BEFORE ensure_foundation_pipeline_workspace
    // so restore_row_maps stays false and owned [0, n_own) stay separate from
    // inner-halo [n_own, n_act). When not under a strict memory budget, pre-grow
    // workspace slabs with modest headroom so small MD halo fluctuations across
    // tiles and steps incur zero steady-state device reallocations.
    const bool need_ws_grow = !strict_budget
        && (foundation_pipeline_workspace_capacity_nodes < n_act_sz
            || foundation_pipeline_workspace_capacity_edges < n_edges_sz);
    const std::size_t ws_target_nodes = need_ws_grow
        ? std::max(
            foundation_pipeline_workspace_capacity_nodes,
            n_act_sz + n_act_sz / 8 + 16)
        : n_act_sz;
    const std::size_t ws_target_edges = need_ws_grow
        ? std::max(
            foundation_pipeline_workspace_capacity_edges,
            n_edges_sz + n_edges_sz / 8 + 64)
        : n_edges_sz;
    const std::size_t row_needed = std::max(n_act_sz, ws_target_nodes);
    if (foundation_pipeline_row_to_node.extent(0) < row_needed) {
        const std::size_t row_cap = grow_capacity(
            foundation_pipeline_row_to_node.extent(0), row_needed, strict_budget);
        foundation_pipeline_row_to_node = Kokkos::View<int*>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "tile_v4 row to node"),
            row_cap);
        state.row_to_node_initialized = 0;
    }
    const std::size_t n_feat_sz = static_cast<std::size_t>(n_feat);
    const std::size_t feat_needed = std::max(n_feat_sz, ws_target_nodes);
    if (foundation_pipeline_node_to_row.extent(0) < feat_needed) {
        const std::size_t feat_cap = grow_capacity(
            foundation_pipeline_node_to_row.extent(0), feat_needed, strict_budget);
        foundation_pipeline_node_to_row = Kokkos::View<int*>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "tile_v4 node to row"),
            feat_cap);
    }

    if (state.row_to_node_initialized < foundation_pipeline_row_to_node.extent(0)) {
        const auto row_to_node = foundation_pipeline_row_to_node;
        const std::size_t fill_begin = state.row_to_node_initialized;
        const std::size_t fill_end = row_to_node.extent(0);
        Kokkos::parallel_for(
            "tile-v4 init row_to_node",
            Kokkos::RangePolicy<execution_space_type, Kokkos::IndexType<std::size_t>>(
                execution_space, fill_begin, fill_end),
            KOKKOS_LAMBDA(const std::size_t idx) {
                row_to_node(idx) = static_cast<int>(idx);
            });
        state.row_to_node_initialized = fill_end;
    }
    if (n_feat > 0) {
        const auto node_to_row = foundation_pipeline_node_to_row;
        Kokkos::parallel_for(
            "tile-v4 init node_to_row",
            Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_feat),
            KOKKOS_LAMBDA(const int local) {
                node_to_row(local) = (local < n_act) ? local : -1;
            });
    }

    foundation_pipeline_row_group_offsets = tile.row_group_offsets;
    foundation_pipeline_row_group_types = tile.row_group_types;
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_stream_offsets_generation = 0;
    foundation_pipeline_graph_offsets_host.clear();

    if (need_ws_grow) {
        ensure_foundation_pipeline_workspace(
            static_cast<int>(ws_target_nodes),
            static_cast<int>(ws_target_edges));
        ensure_execution_result_capacity(
            static_cast<int>(ws_target_nodes),
            static_cast<int>(std::max(n_feat_sz, ws_target_nodes)),
            static_cast<int>(ws_target_edges));
    }
}

template <typename Precision>
void MACEKokkos<Precision>::refresh_tile_v4_single_tile_geometry(
    const std::span<const double> positions,
    const std::size_t staging_slot,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global)
{
    auto& state = ensure_tile_v4_state();
    const auto& cache = state.single_tile_cache;
    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;
    const std::size_t slot = staging_slot & 1u;
    const int n_act = cache.num_active;
    const int n_feat = cache.num_features;
    const int n_edges = cache.num_total_edges;
    const std::size_t n_act_sz = static_cast<std::size_t>(n_act);
    const std::size_t n_feat_sz = static_cast<std::size_t>(n_feat);
    const std::size_t n_edges_sz = static_cast<std::size_t>(n_edges);

    state.wait_staging_slot(execution_space, slot);
    Kokkos::View<double*> pos_sub;
    upload_pinned_to_subview(
        execution_space, state.global_positions, state.pin_positions[slot],
        pos_sub, positions.data(), positions.size(), false,
        "tile_v4 global positions", "tile_v4 pin global positions");
    state.record_staging_slot(execution_space, slot);

    // Rebind exact-extent subviews to the already-resident single-tile CSR.
    execution_prepared_node_types = Kokkos::subview(
        state.storage_node_types, Kokkos::make_pair(std::size_t(0), n_act_sz));
    execution_prepared_feature_types = Kokkos::subview(
        state.storage_feature_types, Kokkos::make_pair(std::size_t(0), n_feat_sz));
    execution_prepared_num_neigh = Kokkos::subview(
        state.storage_num_neigh, Kokkos::make_pair(std::size_t(0), n_act_sz));
    streamed_first_neigh = Kokkos::subview(
        state.storage_first_neigh, Kokkos::make_pair(std::size_t(0), n_act_sz));
    if (n_edges_sz > 0) {
        ensure_dev_storage(
            execution_space, state.storage_xyz, 3 * n_edges_sz, false,
            "tile_v4 tile xyz");
        ensure_dev_storage(
            execution_space, state.storage_radii, n_edges_sz, false,
            "tile_v4 tile radii");
        execution_prepared_neigh_indices = Kokkos::subview(
            state.storage_neigh_indices,
            Kokkos::make_pair(std::size_t(0), n_edges_sz));
        execution_prepared_neigh_types = Kokkos::subview(
            state.storage_neigh_types,
            Kokkos::make_pair(std::size_t(0), n_edges_sz));
        tile_xyz = Kokkos::subview(
            state.storage_xyz,
            Kokkos::make_pair(std::size_t(0), 3 * n_edges_sz));
        tile_radii = Kokkos::subview(
            state.storage_radii,
            Kokkos::make_pair(std::size_t(0), n_edges_sz));
    } else {
        execution_prepared_neigh_indices = Kokkos::View<int*>();
        execution_prepared_neigh_types = Kokkos::View<int*>();
        tile_xyz = Kokkos::View<double*>();
        tile_radii = Kokkos::View<double*>();
    }
    execution_prepared_receiver_feature_indices = Kokkos::subview(
        state.storage_identity_indices, Kokkos::make_pair(std::size_t(0), n_act_sz));
    tile_local_to_global = Kokkos::subview(
        state.storage_local_to_global, Kokkos::make_pair(std::size_t(0), n_feat_sz));

    // Refresh exact double-precision edge displacements and radii on-device.
    if (n_edges > 0) {
        const auto pos = pos_sub;
        const auto l2g = tile_local_to_global;
        const auto recs = state.storage_edge_receivers;
        const auto srcs = execution_prepared_neigh_indices;
        const auto shifts = state.storage_edge_shifts;
        const auto cell = state.global_cell;
        const auto out_xyz = tile_xyz;
        const auto out_r = tile_radii;
        Kokkos::parallel_for(
            "tile-v4 refresh single-tile geometry",
            Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_edges),
            KOKKOS_LAMBDA(const int e) {
                const int g_rec = l2g(recs(e));
                const int g_src = l2g(srcs(e));
                const double sx = static_cast<double>(shifts(3 * e));
                const double sy = static_cast<double>(shifts(3 * e + 1));
                const double sz = static_cast<double>(shifts(3 * e + 2));
                const double dx = pos(3 * g_src) - pos(3 * g_rec)
                    + sx * cell(0) + sy * cell(3) + sz * cell(6);
                const double dy = pos(3 * g_src + 1) - pos(3 * g_rec + 1)
                    + sx * cell(1) + sy * cell(4) + sz * cell(7);
                const double dz = pos(3 * g_src + 2) - pos(3 * g_rec + 2)
                    + sx * cell(2) + sy * cell(5) + sz * cell(8);
                out_xyz(3 * e) = dx;
                out_xyz(3 * e + 1) = dy;
                out_xyz(3 * e + 2) = dz;
                out_r(e) = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
            });
    }

    execution_prepared_node_types_host = cache.tile_node_types;
    if (execution_prepared_receiver_feature_indices_host.size() != n_act_sz) {
        execution_prepared_receiver_feature_indices_host.resize(n_act_sz);
        std::iota(
            execution_prepared_receiver_feature_indices_host.begin(),
            execution_prepared_receiver_feature_indices_host.end(), 0);
    }
    execution_prepared_num_feature_nodes = n_feat;
    execution_prepared_owned_receivers = n_act;
    factorized_prepared_graph_staged_tiled = false;
    foundation_pipeline_positions_geometry_generation = 0;

    factorized_graph_generation_counter += 1;
    if (factorized_graph_generation_counter == 0)
        factorized_graph_generation_counter = 1;
    factorized_prepared_graph_generation =
        factorized_graph_generation_counter;
    factorized_schedule_dirty = false;
    foundation_pipeline_graph_generation = factorized_prepared_graph_generation;
    if (cache.alchemical_active) {
        alchemical_node_weights = Kokkos::subview(
            state.storage_alchemical_node_weights,
            Kokkos::make_pair(std::size_t(0), n_act_sz));
        if (n_edges_sz > 0)
            alchemical_edge_weights = Kokkos::subview(
                state.storage_alchemical_edge_weights,
                Kokkos::make_pair(std::size_t(0), n_edges_sz));
        else
            alchemical_edge_weights = {};
    } else {
        alchemical_node_weights = {};
        alchemical_edge_weights = {};
    }

    foundation_pipeline_row_group_offsets = cache.row_group_offsets;
    foundation_pipeline_row_group_types = cache.row_group_types;
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_stream_offsets_generation = 0;
    foundation_pipeline_graph_offsets_host.clear();
}

template <typename Precision>
void MACEKokkos<Precision>::refresh_tile_v4_multi_tile_verlet_tile(
    const std::size_t tile_idx,
    const Kokkos::View<const double*>& global_positions,
    Kokkos::View<double*>& tile_xyz,
    Kokkos::View<double*>& tile_radii,
    Kokkos::View<int*>& tile_local_to_global,
    int& out_active_edges,
    int& out_owned_edges)
{
    auto& state = ensure_tile_v4_state();
    const auto& ct = state.multi_tile_cache.tiles.at(tile_idx);
    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;

    const int n_own = ct.num_owned;
    const int n_act = ct.num_active;
    const int n_feat = ct.num_features;
    const int n_cand = ct.num_total_edges;
    const int n_own_cand = ct.num_owned_edges;
    const std::size_t n_act_sz = static_cast<std::size_t>(n_act);
    const std::size_t n_cand_sz = static_cast<std::size_t>(n_cand);

    ensure_dev_storage(
        execution_space, state.storage_num_neigh, n_act_sz, false,
        "tile_v4 verlet num_neigh");
    ensure_dev_storage(
        execution_space, state.storage_first_neigh, n_act_sz, false,
        "tile_v4 verlet first_neigh");
    execution_prepared_num_neigh = Kokkos::subview(
        state.storage_num_neigh, Kokkos::make_pair(std::size_t(0), n_act_sz));
    streamed_first_neigh = Kokkos::subview(
        state.storage_first_neigh, Kokkos::make_pair(std::size_t(0), n_act_sz));

    out_active_edges = 0;
    out_owned_edges = 0;
    if (n_cand_sz > 0) {
        ensure_dev_storage(
            execution_space, state.verlet_temp_xyz, 3u * n_cand_sz, false,
            "tile_v4 verlet temp xyz");
        ensure_dev_storage(
            execution_space, state.verlet_temp_radii, n_cand_sz, false,
            "tile_v4 verlet temp radii");
        ensure_dev_storage(
            execution_space, state.verlet_active_flags, n_cand_sz, false,
            "tile_v4 verlet active flags");
        ensure_dev_storage(
            execution_space, state.storage_neigh_indices, n_cand_sz, false,
            "tile_v4 verlet neigh indices");
        ensure_dev_storage(
            execution_space, state.storage_neigh_types, n_cand_sz, false,
            "tile_v4 verlet neigh types");
        ensure_dev_storage(
            execution_space, state.storage_xyz, 3u * n_cand_sz, false,
            "tile_v4 verlet xyz");
        ensure_dev_storage(
            execution_space, state.storage_radii, n_cand_sz, false,
            "tile_v4 verlet radii");

        launch_multi_tile_verlet_classify(
            execution_space, n_cand, r_cut,
            global_positions, state.global_cell,
            ct.d_local_to_global, ct.d_cand_receivers,
            ct.d_cand_sources, ct.d_cand_shifts,
            state.verlet_temp_xyz, state.verlet_temp_radii,
            state.verlet_active_flags);

        if (num_interactions == 2 && n_own < n_act && n_cand > n_own_cand) {
            ensure_dev_storage(
                execution_space, state.verlet_halo_needed, n_act_sz, false,
                "tile_v4 verlet halo needed");
            launch_multi_tile_verlet_prune_halo(
                execution_space, n_act, n_own_cand, n_cand,
                ct.d_cand_receivers, ct.d_cand_sources,
                state.verlet_halo_needed, state.verlet_active_flags);
        }

        launch_multi_tile_verlet_compact(
            execution_space, n_own, n_act,
            ct.d_cand_first_neigh, ct.d_cand_num_neigh,
            ct.d_cand_sources, ct.d_cand_source_types,
            state.verlet_temp_xyz, state.verlet_temp_radii,
            state.verlet_active_flags,
            execution_prepared_num_neigh, streamed_first_neigh,
            state.storage_neigh_indices, state.storage_neigh_types,
            state.storage_xyz, state.storage_radii,
            out_active_edges, out_owned_edges);
    } else if (n_act_sz > 0) {
        Kokkos::deep_copy(execution_space, execution_prepared_num_neigh, 0);
        Kokkos::deep_copy(execution_space, streamed_first_neigh, 0);
    }

    const std::size_t n_active_sz = static_cast<std::size_t>(std::max(out_active_edges, 0));
    execution_prepared_node_types = ct.d_node_types;
    execution_prepared_feature_types = ct.d_feature_types;
    tile_local_to_global = ct.d_local_to_global;
    if (n_active_sz > 0) {
        execution_prepared_neigh_indices = Kokkos::subview(
            state.storage_neigh_indices, Kokkos::make_pair(std::size_t(0), n_active_sz));
        execution_prepared_neigh_types = Kokkos::subview(
            state.storage_neigh_types, Kokkos::make_pair(std::size_t(0), n_active_sz));
        tile_xyz = Kokkos::subview(
            state.storage_xyz, Kokkos::make_pair(std::size_t(0), 3u * n_active_sz));
        tile_radii = Kokkos::subview(
            state.storage_radii, Kokkos::make_pair(std::size_t(0), n_active_sz));
    } else {
        execution_prepared_neigh_indices = Kokkos::View<int*>();
        execution_prepared_neigh_types = Kokkos::View<int*>();
        tile_xyz = Kokkos::View<double*>();
        tile_radii = Kokkos::View<double*>();
    }

    if (state.storage_identity_indices.extent(0) < n_act_sz) {
        ensure_dev_storage(
            execution_space, state.storage_identity_indices, n_act_sz, false,
            "tile_v4 identity indices");
        state.identity_indices_filled = 0;
    }
    if (state.identity_indices_filled < state.storage_identity_indices.extent(0)) {
        const auto id_view = state.storage_identity_indices;
        const std::size_t fill_begin = state.identity_indices_filled;
        const std::size_t fill_end = id_view.extent(0);
        Kokkos::parallel_for(
            "tile-v4 init identity indices",
            Kokkos::RangePolicy<execution_space_type, Kokkos::IndexType<std::size_t>>(
                execution_space, fill_begin, fill_end),
            KOKKOS_LAMBDA(const std::size_t idx) {
                id_view(idx) = static_cast<int>(idx);
            });
        state.identity_indices_filled = fill_end;
    }
    if (n_act_sz > 0) {
        execution_prepared_receiver_feature_indices = Kokkos::subview(
            state.storage_identity_indices,
            Kokkos::make_pair(std::size_t(0), n_act_sz));
    } else {
        execution_prepared_receiver_feature_indices = Kokkos::View<int*>();
    }

    execution_prepared_node_types_host = ct.tile_node_types;
    if (execution_prepared_receiver_feature_indices_host.size() != n_act_sz) {
        execution_prepared_receiver_feature_indices_host.resize(n_act_sz);
        std::iota(
            execution_prepared_receiver_feature_indices_host.begin(),
            execution_prepared_receiver_feature_indices_host.end(), 0);
    }
    execution_prepared_num_feature_nodes = n_feat;
    execution_prepared_owned_receivers = n_act;
    factorized_prepared_graph_staged_tiled = false;
    foundation_pipeline_positions_geometry_generation = 0;

    factorized_graph_generation_counter += 1;
    if (factorized_graph_generation_counter == 0)
        factorized_graph_generation_counter = 1;
    factorized_prepared_graph_generation = factorized_graph_generation_counter;
    factorized_schedule_dirty = false;
    foundation_pipeline_graph_generation = factorized_prepared_graph_generation;
    alchemical_node_weights = {};
    alchemical_edge_weights = {};

    foundation_pipeline_row_group_offsets = ct.row_group_offsets;
    foundation_pipeline_row_group_types = ct.row_group_types;
    foundation_pipeline_active_stream_valid = false;
    foundation_pipeline_stream_offsets_generation = 0;
    foundation_pipeline_graph_offsets_host.clear();
}

template <typename Precision>
void MACEKokkos<Precision>::run_tile_v4_tile_zbl(
    const int num_owned, const int num_total_edges)
{
    const auto execution_space = factorized_execution_space;
    if (num_total_edges > 0) {
        Kokkos::deep_copy(
            execution_space,
            Kokkos::subview(
                foundation_pipeline_directed_forces,
                Kokkos::make_pair(
                    std::size_t(0),
                    3 * static_cast<std::size_t>(num_total_edges))),
            Precision(0));
    }
    if (num_owned <= 0)
        return;
    if (alchemical_weights_active()) {
        zbl.template compute_ZBL_foundation_weighted<Precision>(
            execution_space,
            num_owned,
            foundation_pipeline_row_to_node,
            execution_prepared_node_types,
            execution_prepared_feature_types,
            atomic_numbers,
            foundation_pipeline_receiver_offsets,
            foundation_pipeline_active_neigh_indices,
            foundation_pipeline_geometry,
            foundation_pipeline_edge_weights,
            foundation_pipeline_node_weights,
            foundation_pipeline_directed_forces,
            node_energies,
            has_zbl);
    } else {
        zbl.template compute_ZBL_foundation<Precision>(
            execution_space,
            num_owned,
            foundation_pipeline_row_to_node,
            execution_prepared_node_types,
            execution_prepared_feature_types,
            atomic_numbers,
            foundation_pipeline_receiver_offsets,
            foundation_pipeline_active_neigh_indices,
            foundation_pipeline_geometry,
            foundation_pipeline_directed_forces,
            node_energies,
            has_zbl);
    }
}

template <typename Precision>
void MACEKokkos<Precision>::begin_tile_v4_tile_cursor(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    const int num_active)
{
    cursor.begin_evaluation();
    prepare_foundation_pipeline_active_stream(
        num_active, cursor.xyz_, cursor.radii_, false, 0, num_active);
    cursor.expected_active_epoch_ = foundation_pipeline_active_epoch;
}

template <typename Precision>
void MACEKokkos<Precision>::run_tile_v4_tile_transitions(
    symmetrix::foundation_pipeline::FoundationPipelineCursor<Precision>& cursor,
    std::initializer_list<std::string_view> transitions,
    const bool owned_window,
    const int num_owned,
    const int num_owned_edges,
    const std::vector<std::int32_t>& owned_offsets_host,
    const Kokkos::View<const double*> electric_field)
{
    if (owned_window) {
        foundation_pipeline_tile_row_begin = 0;
        foundation_pipeline_tile_row_count = num_owned;
        foundation_pipeline_tile_edge_begin = 0;
        foundation_pipeline_tile_edge_count = num_owned_edges;
        foundation_pipeline_tile_offsets_host = owned_offsets_host;
    } else {
        foundation_pipeline_tile_row_begin = 0;
        foundation_pipeline_tile_row_count = -1;
        foundation_pipeline_tile_edge_begin = 0;
        foundation_pipeline_tile_edge_count = -1;
        foundation_pipeline_tile_offsets_host.clear();
    }
    const std::vector<std::string>& checkpoints = cursor.checkpoints();
    for (const std::string_view named : transitions) {
        const auto found = std::find_if(
            checkpoints.begin(), checkpoints.end(),
            [named](const std::string& candidate) {
                return std::string_view(candidate) == named;
            });
        if (found == checkpoints.end())
            throw std::logic_error(
                "tile-v4 transition is not on the route: " + std::string(named));
        cursor.position_ = static_cast<std::size_t>(found - checkpoints.begin());
        cursor.transition_consumed_ = false;
        execute_foundation_pipeline_impl(cursor.num_nodes_, electric_field, &cursor);
        ++foundation_pipeline_launch_count;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::apply_tile_v4_density_coordinate_reverse(
    const int num_owned,
    const int num_active,
    const bool fold_a0,
    const bool fold_a1)
{
    if ((!fold_a0 && !fold_a1) || num_active <= 0)
        return;
    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;
    using team_policy_type = Kokkos::TeamPolicy<execution_space_type>;
    using team_member_type = typename team_policy_type::member_type;
    const int gpu_team_size =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        std::min<int>(64, execution_space.concurrency());
#else
        1;
#endif
    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto receiver_offsets = foundation_pipeline_receiver_offsets;
    const auto pair_types = foundation_pipeline_pair_types;
    const auto geometry = foundation_pipeline_geometry;
    const auto compact_forces = foundation_pipeline_directed_forces;
    const auto r0_intervals = foundation_pipeline_r0_spline_intervals;
    const auto r0_coordinates = foundation_pipeline_r0_spline_coordinates;
    const auto r1_intervals = foundation_pipeline_r1_spline_intervals;
    const auto r1_coordinates = foundation_pipeline_r1_spline_coordinates;
    const auto spline0 = A0_splines;
    const auto spline1 = A1_splines;
    const auto dot0 = foundation_pipeline_density_dot0;
    const auto dot1 = foundation_pipeline_density_dot1;
    const auto inverse0 = foundation_pipeline_inverse_density0;
    const auto inverse1 = foundation_pipeline_inverse_density1;
    const bool weighted = alchemical_weights_active();
    const auto scale_edge_weights = foundation_pipeline_edge_weights;
    Kokkos::parallel_for(
        "tile-v4 tile density coordinate reverse",
        team_policy_type(execution_space, num_active, gpu_team_size),
        KOKKOS_LAMBDA(const team_member_type& team) {
            const int row = team.league_rank();
            const int node = row_to_node(row);
            const bool do_a1 = fold_a1 && (row < num_owned);
            Precision inverse_scale0 = Precision(0);
            Precision density_scale0 = Precision(0);
            Precision inverse_scale1 = Precision(0);
            Precision density_scale1 = Precision(0);
            if (fold_a0) {
                const Precision inv = inverse0(node);
                inverse_scale0 = inv * inv;
                density_scale0 = dot0(node);
            }
            if (do_a1) {
                const Precision inv = inverse1(node);
                inverse_scale1 = inv * inv;
                density_scale1 = dot1(node);
            }
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row + 1);
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, end - begin),
                [=](const int offset) {
                    const int edge = begin + offset;
                    const int pair = pair_types(edge);
                    const Precision edge_weight = weighted
                        ? static_cast<Precision>(scale_edge_weights(edge))
                        : Precision(1);
                    if (fold_a0) {
                        const auto point0 = spline0.cached_evaluation_point(
                            r0_intervals(edge),
                            static_cast<double>(r0_coordinates(edge)));
                        Precision value = Precision(0);
                        Precision derivative = Precision(0);
                        if constexpr (std::is_same_v<Precision, float>)
                            spline0.evaluate_function_float(
                                pair, point0, 0, value, derivative);
                        else
                            spline0.evaluate_function(
                                pair, point0, 0, value, derivative);
                        const Precision scale =
                            density_scale0 * inverse_scale0 * derivative * edge_weight;
                        compact_forces(3 * edge) += scale * geometry(4 * edge);
                        compact_forces(3 * edge + 1) += scale * geometry(4 * edge + 1);
                        compact_forces(3 * edge + 2) += scale * geometry(4 * edge + 2);
                    }
                    if (do_a1) {
                        const auto point1 = spline1.cached_evaluation_point(
                            r1_intervals(edge),
                            static_cast<double>(r1_coordinates(edge)));
                        Precision value = Precision(0);
                        Precision derivative = Precision(0);
                        if constexpr (std::is_same_v<Precision, float>)
                            spline1.evaluate_function_float(
                                pair, point1, 0, value, derivative);
                        else
                            spline1.evaluate_function(
                                pair, point1, 0, value, derivative);
                        const Precision scale =
                            density_scale1 * inverse_scale1 * derivative * edge_weight;
                        compact_forces(3 * edge) += scale * geometry(4 * edge);
                        compact_forces(3 * edge + 1) += scale * geometry(4 * edge + 1);
                        compact_forces(3 * edge + 2) += scale * geometry(4 * edge + 2);
                    }
                });
        });
}

template <typename Precision>
void MACEKokkos<Precision>::fold_tile_v4_tile_outputs(
    const int num_owned,
    const int num_active,
    const int num_active_edges,
    const bool fold_a0,
    const bool fold_a1,
    const double volume,
    Kokkos::View<const int*> tile_local_to_global,
    Kokkos::View<double*> global_forces,
    Kokkos::View<double*> global_stress)
{
    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;
    using team_policy_type = Kokkos::TeamPolicy<execution_space_type>;
    using team_member_type = typename team_policy_type::member_type;
    const int gpu_team_size =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        std::min<int>(64, execution_space.concurrency());
#else
        1;
#endif

    // 1. Density coordinate reverse:
    //    - A0 on all active rows [0, num_active)
    //    - A1 on owned rows [0, num_owned) only
    apply_tile_v4_density_coordinate_reverse(
        num_owned, num_active, fold_a0, fold_a1);

    // 2. Team-parallel scatter of tile directed forces into global FP64 atom_forces.
    if (num_active > 0 && num_active_edges > 0) {
        const auto row_to_node = foundation_pipeline_row_to_node;
        const auto receiver_offsets = foundation_pipeline_receiver_offsets;
        const auto neigh_indices = foundation_pipeline_active_neigh_indices;
        const auto compact_forces = foundation_pipeline_directed_forces;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        Kokkos::parallel_for(
            "tile-v4 tile force scatter",
            team_policy_type(execution_space, num_active, gpu_team_size),
            KOKKOS_LAMBDA(const team_member_type& team) {
                const int row = team.league_rank();
                const int local_rec = row_to_node(row);
                const int global_rec = tile_local_to_global(local_rec);
                const int begin = receiver_offsets(row);
                const int end = receiver_offsets(row + 1);
                double sx = 0.0;
                double sy = 0.0;
                double sz = 0.0;
                for (int edge = begin + team.team_rank();
                     edge < end;
                     edge += team.team_size()) {
                    const int local_src = neigh_indices(edge);
                    const int global_src = tile_local_to_global(local_src);
                    const double fx = static_cast<double>(compact_forces(3 * edge));
                    const double fy = static_cast<double>(compact_forces(3 * edge + 1));
                    const double fz = static_cast<double>(compact_forces(3 * edge + 2));
                    const std::size_t g3 = 3 * static_cast<std::size_t>(global_src);
                    Kokkos::atomic_add(&global_forces(g3), fx);
                    Kokkos::atomic_add(&global_forces(g3 + 1), fy);
                    Kokkos::atomic_add(&global_forces(g3 + 2), fz);
                    sx += fx;
                    sy += fy;
                    sz += fz;
                }
                team.team_reduce(Kokkos::Sum<double>(sx));
                team.team_reduce(Kokkos::Sum<double>(sy));
                team.team_reduce(Kokkos::Sum<double>(sz));
                Kokkos::single(Kokkos::PerTeam(team), [=]() {
                    const std::size_t r3 = 3 * static_cast<std::size_t>(global_rec);
                    Kokkos::atomic_add(&global_forces(r3), -sx);
                    Kokkos::atomic_add(&global_forces(r3 + 1), -sy);
                    Kokkos::atomic_add(&global_forces(r3 + 2), -sz);
                });
            });
#else
        Kokkos::parallel_for(
            "tile-v4 tile force scatter",
            Kokkos::RangePolicy<execution_space_type>(
                execution_space, 0, num_active),
            KOKKOS_LAMBDA(const int row) {
                const int local_rec = row_to_node(row);
                const int global_rec = tile_local_to_global(local_rec);
                double sum[3] = {0.0, 0.0, 0.0};
                const int begin = receiver_offsets(row);
                const int end = receiver_offsets(row + 1);
                for (int edge = begin; edge < end; ++edge) {
                    const int local_src = neigh_indices(edge);
                    const int global_src = tile_local_to_global(local_src);
                    const std::size_t g3 = 3 * static_cast<std::size_t>(global_src);
                    for (int c = 0; c < 3; ++c) {
                        const double f = static_cast<double>(
                            compact_forces(3 * edge + c));
                        Kokkos::atomic_add(&global_forces(g3 + c), f);
                        sum[c] += f;
                    }
                }
                const std::size_t r3 = 3 * static_cast<std::size_t>(global_rec);
                for (int c = 0; c < 3; ++c)
                    Kokkos::atomic_add(&global_forces(r3 + c), -sum[c]);
            });
#endif
    }

    // 3. Asynchronous edge-parallel team reduction for tile virial/stress
    //    directly into global_stress (zero host fence, zero scratch allocation).
    if (volume > 0.0 && num_active_edges > 0) {
        const auto geometry = foundation_pipeline_geometry;
        const auto compact_forces = foundation_pipeline_directed_forces;
        const double scale = -1.0 / volume;
        const int num_teams = std::max(
            1, std::min<int>(256, (num_active_edges + 255) / 256));
        Kokkos::parallel_for(
            "tile-v4 tile stress accumulate",
            team_policy_type(execution_space, num_teams, gpu_team_size),
            KOKKOS_LAMBDA(const team_member_type& team) {
                double s[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                const int tid = team.league_rank() * team.team_size()
                    + team.team_rank();
                const int stride = team.league_size() * team.team_size();
                for (int edge = tid; edge < num_active_edges; edge += stride) {
                    const double radius = static_cast<double>(geometry(4 * edge + 3));
                    const double dx = static_cast<double>(geometry(4 * edge)) * radius;
                    const double dy = static_cast<double>(geometry(4 * edge + 1)) * radius;
                    const double dz = static_cast<double>(geometry(4 * edge + 2)) * radius;
                    const double fx = static_cast<double>(compact_forces(3 * edge));
                    const double fy = static_cast<double>(compact_forces(3 * edge + 1));
                    const double fz = static_cast<double>(compact_forces(3 * edge + 2));
                    const double s_xy = 0.5 * (dx * fy + dy * fx);
                    const double s_xz = 0.5 * (dx * fz + dz * fx);
                    const double s_yz = 0.5 * (dy * fz + dz * fy);
                    s[0] += dx * fx; s[1] += s_xy;    s[2] += s_xz;
                    s[3] += s_xy;    s[4] += dy * fy; s[5] += s_yz;
                    s[6] += s_xz;    s[7] += s_yz;    s[8] += dz * fz;
                }
                for (int c = 0; c < 9; ++c)
                    team.team_reduce(Kokkos::Sum<double>(s[c]));
                Kokkos::single(Kokkos::PerTeam(team), [=]() {
                    for (int c = 0; c < 9; ++c)
                        Kokkos::atomic_add(&global_stress(c), scale * s[c]);
                });
            });
    }
}

template <typename Precision>
void MACEKokkos<Precision>::fold_tile_v4_tile_becs(
    const int num_owned,
    const int num_active,
    const int num_active_edges,
    const bool fold_a0,
    const bool fold_a1,
    const int field_axis,
    const double scale,
    Kokkos::View<const int*> tile_local_to_global,
    Kokkos::View<double*> global_becs)
{
    apply_tile_v4_density_coordinate_reverse(
        num_owned, num_active, fold_a0, fold_a1);
    if (num_active <= 0 || num_active_edges <= 0)
        return;

    const auto execution_space = factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;
    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto receiver_offsets = foundation_pipeline_receiver_offsets;
    const auto neigh_indices = foundation_pipeline_active_neigh_indices;
    const auto compact_forces = foundation_pipeline_directed_forces;
    const std::size_t axis_offset = 3u * static_cast<std::size_t>(field_axis);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    using team_policy_type = Kokkos::TeamPolicy<execution_space_type>;
    using team_member_type = typename team_policy_type::member_type;
    const int gpu_team_size = std::min<int>(64, execution_space.concurrency());
    Kokkos::parallel_for(
        "tile-v4 tile becs scatter",
        team_policy_type(execution_space, num_active, gpu_team_size),
        KOKKOS_LAMBDA(const team_member_type& team) {
            const int row = team.league_rank();
            const int local_rec = row_to_node(row);
            const int global_rec = tile_local_to_global(local_rec);
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row + 1);
            double sx = 0.0;
            double sy = 0.0;
            double sz = 0.0;
            for (int edge = begin + team.team_rank();
                 edge < end;
                 edge += team.team_size()) {
                const int local_src = neigh_indices(edge);
                const int global_src = tile_local_to_global(local_src);
                const double fx = scale * static_cast<double>(compact_forces(3 * edge));
                const double fy = scale * static_cast<double>(compact_forces(3 * edge + 1));
                const double fz = scale * static_cast<double>(compact_forces(3 * edge + 2));
                const std::size_t g9 =
                    9u * static_cast<std::size_t>(global_src) + axis_offset;
                Kokkos::atomic_add(&global_becs(g9), fx);
                Kokkos::atomic_add(&global_becs(g9 + 1u), fy);
                Kokkos::atomic_add(&global_becs(g9 + 2u), fz);
                sx += fx;
                sy += fy;
                sz += fz;
            }
            team.team_reduce(Kokkos::Sum<double>(sx));
            team.team_reduce(Kokkos::Sum<double>(sy));
            team.team_reduce(Kokkos::Sum<double>(sz));
            Kokkos::single(Kokkos::PerTeam(team), [=]() {
                const std::size_t r9 =
                    9u * static_cast<std::size_t>(global_rec) + axis_offset;
                Kokkos::atomic_add(&global_becs(r9), -sx);
                Kokkos::atomic_add(&global_becs(r9 + 1u), -sy);
                Kokkos::atomic_add(&global_becs(r9 + 2u), -sz);
            });
        });
#else
    Kokkos::parallel_for(
        "tile-v4 tile becs scatter",
        Kokkos::RangePolicy<execution_space_type>(
            execution_space, 0, num_active),
        KOKKOS_LAMBDA(const int row) {
            const int local_rec = row_to_node(row);
            const int global_rec = tile_local_to_global(local_rec);
            double sum[3] = {0.0, 0.0, 0.0};
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row + 1);
            for (int edge = begin; edge < end; ++edge) {
                const int local_src = neigh_indices(edge);
                const int global_src = tile_local_to_global(local_src);
                const std::size_t g9 =
                    9u * static_cast<std::size_t>(global_src) + axis_offset;
                for (int c = 0; c < 3; ++c) {
                    const double f = scale * static_cast<double>(
                        compact_forces(3 * edge + c));
                    Kokkos::atomic_add(&global_becs(g9 + static_cast<std::size_t>(c)), f);
                    sum[c] += f;
                }
            }
            const std::size_t r9 =
                9u * static_cast<std::size_t>(global_rec) + axis_offset;
            for (int c = 0; c < 3; ++c)
                Kokkos::atomic_add(&global_becs(r9 + static_cast<std::size_t>(c)), -sum[c]);
        });
#endif
}

template <typename Precision>
std::map<std::string, std::string>
MACEKokkos<Precision>::tile_v4_report() const
{
    return {
        {"plan", "foundation-pipeline-v4-tiled"},
        {"enabled", tile_v4_plan_active ? "true" : "false"},
        {"state_policy", use_foundation_adjoint_reuse()
            ? "reuse-adjoints-v1" : "full-retention-v1"},
        {"system_atoms", std::to_string(tile_v4_last_system_atoms)},
        {"tile_atoms", std::to_string(tile_v4_last_tile_atoms)},
        {"tile_count", std::to_string(tile_v4_last_tile_count)},
        {"max_tile_owned", std::to_string(tile_v4_last_max_tile_owned)},
        {"max_tile_active_nodes", std::to_string(tile_v4_last_max_tile_active_nodes)},
        {"max_tile_feature_nodes", std::to_string(tile_v4_last_max_tile_feature_nodes)},
        {"max_tile_edges", std::to_string(tile_v4_last_max_tile_edges)},
        {"workspace_peak_bytes", std::to_string(tile_v4_last_workspace_peak_bytes)},
        {"persistent_bytes", std::to_string(tile_v4_last_persistent_bytes)},
        {"topology_cache_hits", std::to_string(tile_v4_topology_cache_hits)},
        {"topology_cache_misses", std::to_string(tile_v4_topology_cache_misses)},
        {"spatial_search_backend", tile_v4_spatial_search_backend},
    };
}

template <typename Precision>
symmetrix::foundation_pipeline::FoundationPipelineReducedResult
MACEKokkos<Precision>::compute_tile_v4_foundation_pipeline_evaluation(
    const std::span<const double> positions,
    const std::span<const int> node_types_in,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const std::int64_t tile_atoms,
    const double volume,
    const std::size_t memory_budget_bytes,
    const TileV4EvaluationOptions& options)
{
    using namespace symmetrix::foundation_pipeline;
    using namespace symmetrix::spatial_tiles;
    const bool alchemical_active = options.alchemical_active();
    validate_tile_v4_admission(false, volume, pbc, alchemical_active);

    const bool field_coupling = has_field_coupling;
    const bool compute_polarizability = options.compute_polarizability;
    const bool compute_becs = options.compute_becs;
    const bool compute_responses = compute_polarizability || compute_becs;
    double resolved_field_volume = 1.0;
    if (field_coupling) {
        if (options.electric_field.size() != 3)
            throw std::invalid_argument(
                "tile-v4 MACEField evaluation requires a 3-element electric_field.");
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(options.electric_field[static_cast<std::size_t>(c)]))
                throw std::invalid_argument(
                    "tile-v4 MACEField electric_field entries must be finite.");
        }
        if (!std::isfinite(options.field_volume) || options.field_volume < 0.0)
            throw std::invalid_argument(
                "tile-v4 MACEField field_volume must be finite and non-negative.");
        resolved_field_volume = (options.field_volume > 0.0)
            ? options.field_volume
            : ((volume > 0.0) ? volume : 1.0);
        if (compute_responses
            && (!std::isfinite(options.response_field_step)
                || !(options.response_field_step > 0.0)))
            throw std::invalid_argument(
                "tile-v4 MACEField response_field_step must be positive and finite.");
        if (compute_polarizability
            && (!std::isfinite(options.eps0) || !(options.eps0 > 0.0)))
            throw std::invalid_argument(
                "tile-v4 MACEField eps0 must be positive and finite.");
    } else {
        if (!options.electric_field.empty() || compute_responses)
            throw std::invalid_argument(
                "tile-v4 field inputs and response requests require a MACEField model.");
    }

    auto& state = ensure_tile_v4_state();
    const std::size_t num_atoms = node_types_in.size();
    const int num_species = static_cast<int>(atomic_numbers_host.size());
    const auto execution_space = factorized_execution_space;

    const std::size_t num_owned = (options.num_owned_atoms >= 0)
        ? static_cast<std::size_t>(options.num_owned_atoms)
        : num_atoms;
    const bool has_ghosts = num_owned < num_atoms;
    if (options.num_owned_atoms >= 0 && num_owned > num_atoms)
        throw std::invalid_argument(
            "tile-v4 num_owned_atoms cannot exceed total atom count.");
    if (has_ghosts) {
        if (pbc[0] != 0 || pbc[1] != 0 || pbc[2] != 0)
            throw std::invalid_argument(
                "tile-v4 owned-plus-ghost mode requires pbc=(0,0,0).");
        if (alchemical_active)
            throw std::invalid_argument(
                "tile-v4 owned-plus-ghost mode does not support alchemical descriptors.");
    }

    TileAlchemicalDescriptor alchemical_desc{};
    if (alchemical_active) {
        if (options.atom_virtual_offsets.size() != num_atoms + 1u)
            throw std::invalid_argument(
                "tile-v4 alchemical atom_virtual_offsets must have length N + 1.");
        if (options.virtual_types.size() != options.virtual_slots.size())
            throw std::invalid_argument(
                "tile-v4 alchemical virtual_types and virtual_slots must match in length.");
        if (options.atom_virtual_offsets[0] != 0)
            throw std::invalid_argument(
                "tile-v4 alchemical atom_virtual_offsets must start at 0.");
        for (std::size_t g = 0; g < num_atoms; ++g) {
            if (options.atom_virtual_offsets[g + 1u] <= options.atom_virtual_offsets[g])
                throw std::invalid_argument(
                    "tile-v4 alchemical atom_virtual_offsets must be strictly increasing "
                    "(every physical atom must own at least one virtual copy).");
        }
        const std::size_t n_virt = options.virtual_types.size();
        if (static_cast<std::size_t>(options.atom_virtual_offsets[num_atoms]) != n_virt)
            throw std::invalid_argument(
                "tile-v4 alchemical atom_virtual_offsets.back() must equal virtual_types.size().");
        const int num_slots = static_cast<int>(options.slot_weights.size());
        for (std::size_t v = 0; v < n_virt; ++v) {
            const int sp = options.virtual_types[v];
            if (sp < 0 || sp >= num_species)
                throw std::invalid_argument(
                    "tile-v4 alchemical virtual_types contains an out-of-range species.");
            const int sl = options.virtual_slots[v];
            if (sl < -1 || sl >= num_slots)
                throw std::invalid_argument(
                    "tile-v4 alchemical virtual_slots contains an out-of-range slot index.");
        }
        for (std::size_t s = 0; s < options.slot_weights.size(); ++s) {
            if (!std::isfinite(options.slot_weights[s]))
                throw std::invalid_argument(
                    "tile-v4 alchemical slot_weights must be finite.");
        }
        alchemical_desc = TileAlchemicalDescriptor{
            options.atom_virtual_offsets,
            options.virtual_types,
            options.virtual_slots,
            options.slot_weights,
        };
    }

    if (num_owned == 0) {
        symmetrix::spatial_tiles::build_spatial_cell_list_into(
            positions, node_types_in, cell, pbc, r_cut, num_species,
            state.cell_list, static_cast<int>(num_owned));
        FoundationPipelineReducedResult empty;
        empty.atom_forces.assign(3 * num_atoms, 0.0);
        empty.stress.assign(9, 0.0);
        if (field_coupling) {
            empty.electric_field_adj.assign(3, 0.0);
            empty.polarization.assign(3, 0.0);
            if (compute_polarizability)
                empty.polarizability.assign(9, 0.0);
            if (compute_becs)
                empty.becs.assign(9 * num_atoms, 0.0);
        }
        tile_v4_last_system_atoms = num_owned;
        tile_v4_last_tile_count = 0;
        tile_v4_last_tile_atoms = 0;
        tile_v4_last_max_tile_owned = 0;
        tile_v4_last_max_tile_active_nodes = 0;
        tile_v4_last_max_tile_feature_nodes = 0;
        tile_v4_last_max_tile_edges = 0;
        tile_v4_last_workspace_peak_bytes = 0;
        tile_v4_last_persistent_bytes = state.cell_list.persistent_bytes();
        return empty;
    }

    // Initialize system-wide active species tables ONCE so every tile shares
    // identical R0/R1/Q tables regardless of which species appear in a tile.
    prepare_tile_v4_active_types(
        alchemical_active ? options.virtual_types : node_types_in);

    // Activate tile-v4 guard BEFORE policy/cache/workspace checks so
    // foundation_pipeline_ghost_feature_graph() sees foundation_tile_v4_active
    // consistently even on direct native calls without _set_tile_v4_options.
    struct TileV4StateGuard {
        MACEKokkos& eval;
        Kokkos::View<double*> saved_node_energies;
        Kokkos::View<double*> saved_electric_field_adj;
        Kokkos::View<double*> saved_alchemical_node_weights;
        Kokkos::View<double*> saved_alchemical_edge_weights;
        bool saved_geometry_segmented = false;
        bool committed = false;
        ~TileV4StateGuard()
        {
            eval.foundation_pipeline_tile_row_begin = 0;
            eval.foundation_pipeline_tile_row_count = -1;
            eval.foundation_pipeline_tile_edge_begin = 0;
            eval.foundation_pipeline_tile_edge_count = -1;
            eval.foundation_pipeline_tile_offsets_host.clear();
            eval.foundation_pipeline_tile_carving = false;
            eval.foundation_pipeline_tiled_walk_folds = false;
            eval.foundation_tile_v4_active = false;
            eval.foundation_tile_v4_tile_has_skin = false;
            eval.alchemical_node_weights = {};
            eval.alchemical_edge_weights = {};
            // Invalidate the prepared whole-graph token so a subsequent untiled
            // call on the same evaluator never mistakes tile-v4's tile-local
            // execution_prepared_* views for a previously prepared full graph.
            eval.invalidate_factorized_prepared_graph();
            eval.factorized_prepared_geometry_segmented = saved_geometry_segmented;
            eval.alchemical_node_weights = saved_alchemical_node_weights;
            eval.alchemical_edge_weights = saved_alchemical_edge_weights;
            eval.factorized_schedule_dirty = true;
            eval.foundation_pipeline_graph_generation = 0;
            eval.foundation_pipeline_active_stream_valid = false;
            if (!committed) {
                eval.node_energies = saved_node_energies;
                eval.electric_field_adj = saved_electric_field_adj;
            }
        }
    } guard{
        *this,
        node_energies,
        electric_field_adj,
        alchemical_node_weights,
        alchemical_edge_weights,
        factorized_prepared_geometry_segmented,
        false,
    };

    foundation_tile_v4_active = true;
    foundation_pipeline_tiled_walk_folds = true;
    factorized_prepared_geometry_segmented = false;
    foundation_pipeline_plan_id = "foundation-pipeline-v4-tiled";

    // Resolve device vs. host spatial search (alchemical expands on host).
    const auto search_mode = symmetrix::spatial_tiles::resolve_spatial_search_mode();
    const bool use_device_search =
        (search_mode == symmetrix::spatial_tiles::SpatialSearchMode::device)
        && !alchemical_active;
    tile_v4_spatial_search_backend = use_device_search ? "device" : "host";

    // Check whether this call targets the single-tile (B >= N, unbudgeted)
    // or multi-tile (B < N, unbudgeted, neighbor_skin > 0) exact Verlet-skin
    // cached topology fast path (disabled when explicit external ghosts are
    // passed since host ghost lists rebuild externally).
    const std::int64_t num_owned_i64 = static_cast<std::int64_t>(num_owned);
    const bool single_tile_eligible = !has_ghosts
        && (memory_budget_bytes == 0)
        && ((tile_atoms > 0 && tile_atoms >= num_owned_i64)
            || (tile_atoms == 0 && kDefaultTileV4AutoTileAtoms >= num_owned_i64));
    const std::int64_t requested_multi_tile_atoms =
        (tile_atoms > 0) ? std::min(tile_atoms, num_owned_i64)
                         : std::min(kDefaultTileV4AutoTileAtoms, num_owned_i64);
    const bool multi_tile_verlet_eligible = use_device_search
        && !single_tile_eligible
        && !has_ghosts
        && !alchemical_active
        && (memory_budget_bytes == 0)
        && (tile_v4_neighbor_skin > 0.0)
        && std::isfinite(r_cut + tile_v4_neighbor_skin);
    const bool cache_hit = single_tile_eligible
        && tile_v4_workspace_owned
        && tile_v4_workspace_reuse_adjoints == use_foundation_adjoint_reuse()
        && state.single_tile_cache_matches(
            positions, node_types_in, cell, pbc, num_interactions, alchemical_desc);
    const bool multi_tile_cache_hit = multi_tile_verlet_eligible
        && tile_v4_workspace_owned
        && tile_v4_workspace_reuse_adjoints == use_foundation_adjoint_reuse()
        && state.multi_tile_cache_matches(
            positions, node_types_in, cell, pbc, num_interactions,
            requested_multi_tile_atoms, tile_v4_neighbor_skin);

    std::int64_t resolved_tile_atoms = num_owned_i64;
    if (multi_tile_cache_hit) {
        resolved_tile_atoms = state.multi_tile_cache.tile_atoms;
    } else if (!cache_hit) {
        if (single_tile_eligible) {
            const double skin = std::min(0.4, 0.1 * r_cut);
            symmetrix::spatial_tiles::build_spatial_cell_list_into(
                positions, node_types_in, cell, pbc, r_cut + skin, num_species,
                state.cell_list, static_cast<int>(num_owned));
            resolved_tile_atoms = num_owned_i64;
            symmetrix::spatial_tiles::partition_spatial_morton_tiles_into(
                state.cell_list, resolved_tile_atoms, state.partition);
            state.multi_tile_cache.clear();
        } else if (multi_tile_verlet_eligible) {
            symmetrix::spatial_tiles::build_spatial_cell_list_into(
                positions, node_types_in, cell, pbc,
                r_cut + tile_v4_neighbor_skin, num_species,
                state.cell_list, static_cast<int>(num_owned));
            resolved_tile_atoms = requested_multi_tile_atoms;
            if (state.cell_list.all_periodic && resolved_tile_atoms < num_owned_i64) {
                symmetrix::spatial_tiles::partition_periodic_verlet_tiles_into(
                    state.cell_list, resolved_tile_atoms, state.partition);
            } else {
                symmetrix::spatial_tiles::partition_spatial_morton_tiles_into(
                    state.cell_list, resolved_tile_atoms, state.partition);
            }
            state.single_tile_cache.valid = false;
        } else {
            symmetrix::spatial_tiles::build_spatial_cell_list_into(
                positions, node_types_in, cell, pbc, r_cut, num_species,
                state.cell_list, static_cast<int>(num_owned));
            auto [per_node_bytes, per_edge_bytes] =
                tile_v4_per_unit_workspace_bytes();
            if (alchemical_active) {
                const std::size_t virt_mult = std::max<std::size_t>(
                    1u, (options.virtual_types.size() + num_atoms - 1u) / num_atoms);
                per_node_bytes = checked_tile_v4_mul(per_node_bytes, virt_mult);
                per_edge_bytes = checked_tile_v4_mul(
                    per_edge_bytes, checked_tile_v4_mul(virt_mult, virt_mult));
            }
            resolved_tile_atoms = symmetrix::spatial_tiles::plan_spatial_tile_atoms(
                state.cell_list, num_interactions, per_node_bytes,
                per_edge_bytes, tile_atoms, memory_budget_bytes,
                kDefaultTileV4AutoTileAtoms);
            symmetrix::spatial_tiles::partition_spatial_morton_tiles_into(
                state.cell_list, resolved_tile_atoms, state.partition);
            state.single_tile_cache.valid = false;
            state.multi_tile_cache.clear();
        }
    }

    (void)maybe_reset_tile_v4_workspace(resolved_tile_atoms, memory_budget_bytes);

    // Persistent minimal system-sized FP64 output accumulators (high-water).
    // Energies are owned-only [0, num_owned); forces cover owned + ghosts
    // [0, num_atoms) so LAMMPS reverse_comm sums ghost forces back to owners.
    ensure_dev_storage(
        execution_space, state.global_node_energies, num_owned, false,
        "tile_v4 global node energies");
    ensure_dev_storage(
        execution_space, state.global_atom_forces, 3 * num_atoms, false,
        "tile_v4 global atom forces");
    ensure_dev_storage(
        execution_space, state.global_stress, 9, false, "tile_v4 global stress");
    auto global_node_energies = Kokkos::subview(
        state.global_node_energies, Kokkos::make_pair(std::size_t(0), num_owned));
    auto global_atom_forces = Kokkos::subview(
        state.global_atom_forces, Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
    auto global_stress = Kokkos::subview(
        state.global_stress, Kokkos::make_pair(std::size_t(0), std::size_t(9)));
    Kokkos::deep_copy(execution_space, global_node_energies, 0.0);
    Kokkos::deep_copy(execution_space, global_atom_forces, 0.0);
    Kokkos::deep_copy(execution_space, global_stress, 0.0);

    Kokkos::View<double*> device_fields;
    Kokkos::View<double*> global_field_adj;
    Kokkos::View<double*> tile_field_adj;
    Kokkos::View<double*> global_becs;
    Kokkos::View<const double*> base_field_view;
    if (field_coupling) {
        std::array<double, 21> host_fields{};
        for (int c = 0; c < 3; ++c)
            host_fields[static_cast<std::size_t>(c)] =
                options.electric_field[static_cast<std::size_t>(c)];
        for (int axis = 0; axis < 3; ++axis) {
            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const int slot = 1 + 2 * axis + s_idx;
                const double sign = (s_idx == 0) ? 1.0 : -1.0;
                for (int c = 0; c < 3; ++c) {
                    host_fields[3u * static_cast<std::size_t>(slot)
                                + static_cast<std::size_t>(c)] =
                        options.electric_field[static_cast<std::size_t>(c)]
                        + (c == axis ? sign * options.response_field_step : 0.0);
                }
            }
        }
        upload_pinned_to_subview(
            execution_space, state.device_field_vectors, state.pin_field_vectors,
            device_fields, host_fields.data(), host_fields.size(), false,
            "tile_v4 field vectors", "tile_v4 pin field vectors");
        base_field_view = Kokkos::subview(
            device_fields, Kokkos::make_pair(std::size_t(0), std::size_t(3)));
        ensure_dev_storage(
            execution_space, state.global_field_adj, 21, false,
            "tile_v4 global field adj");
        global_field_adj = Kokkos::subview(
            state.global_field_adj, Kokkos::make_pair(std::size_t(0), std::size_t(21)));
        Kokkos::deep_copy(execution_space, global_field_adj, 0.0);
        // Keep per-tile electric_field_adj distinct from state.global_field_adj
        // so tile execution and repeated calls never alias the global accumulator.
        ensure_dev_storage(
            execution_space, state.tile_field_adj, 3, false,
            "tile_v4 tile field adj");
        electric_field_adj = Kokkos::subview(
            state.tile_field_adj, Kokkos::make_pair(std::size_t(0), std::size_t(3)));
        Kokkos::deep_copy(execution_space, electric_field_adj, 0.0);
        if (compute_becs) {
            ensure_dev_storage(
                execution_space, state.global_becs, 9 * num_atoms, false,
                "tile_v4 global becs");
            global_becs = Kokkos::subview(
                state.global_becs, Kokkos::make_pair(std::size_t(0), 9 * num_atoms));
            Kokkos::deep_copy(execution_space, global_becs, 0.0);
        }
    }

    Kokkos::View<double*> tile_xyz;
    Kokkos::View<double*> tile_radii;
    Kokkos::View<int*> tile_local_to_global;

    std::size_t max_owned = 0;
    std::size_t max_active = 0;
    std::size_t max_features = 0;
    std::size_t max_edges = 0;
    std::size_t peak_workspace = 0;
    std::size_t num_tiles_run = 0;
    const std::size_t channels = static_cast<std::size_t>(
        foundation_stage_topology.channels);
    const std::size_t hidden = static_cast<std::size_t>(std::max(num_LM, 1));
    const std::vector<std::int32_t> empty_offsets;

    auto execute_loaded_tile = [&](
        const int n_own,
        const int n_act,
        const int n_edges_cand,
        const int n_own_edges_cand,
        const std::vector<int>& first_neigh_host,
        const bool has_skin) {
        foundation_tile_v4_tile_has_skin = has_skin;
        FoundationPipelineCursor<Precision> cursor(
            *this,
            Kokkos::View<const double*>(tile_xyz),
            Kokkos::View<const double*>(tile_radii),
            base_field_view,
            false);
        begin_tile_v4_tile_cursor(cursor, n_act);

        const int active_edges = static_cast<int>(foundation_pipeline_active_compact_edges);
        int actual_owned_edges = n_own_edges_cand;
        state.owned_offsets_host.clear();
        if (num_interactions == 2 && n_own < n_act) {
            if (!has_skin && active_edges == n_edges_cand
                && first_neigh_host.size() >= static_cast<std::size_t>(n_own)) {
                state.owned_offsets_host.resize(static_cast<std::size_t>(n_own) + 1);
                for (int r = 0; r < n_own; ++r)
                    state.owned_offsets_host[static_cast<std::size_t>(r)] =
                        first_neigh_host[static_cast<std::size_t>(r)];
                state.owned_offsets_host[static_cast<std::size_t>(n_own)] =
                    n_own_edges_cand;
            } else {
                auto host_off = Kokkos::create_mirror_view(
                    Kokkos::HostSpace(),
                    Kokkos::subview(
                        foundation_pipeline_receiver_offsets,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_own) + 1)));
                Kokkos::deep_copy(
                    execution_space, host_off,
                    Kokkos::subview(
                        foundation_pipeline_receiver_offsets,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_own) + 1)));
                execution_space.fence("tile-v4 tile owned receiver offsets");
                state.owned_offsets_host.assign(
                    host_off.data(),
                    host_off.data() + static_cast<std::size_t>(n_own) + 1);
                actual_owned_edges = state.owned_offsets_host.back();
            }
        }

        auto run_one_pass = [&](
            const Kokkos::View<const double*>& pass_field,
            const bool run_full_reverse) {
            run_tile_v4_tile_zbl(n_own, active_edges);

            if (num_interactions == 1) {
                run_tile_v4_tile_transitions(
                    cursor,
                    {"r0_forward", "gemm_r0_forward", "m0_forward", "gemm_h1_forward",
                     "readout", "gemm_h1_reverse", "m0_reverse", "gemm_r0_reverse",
                     "r0_reverse"},
                    false, n_own, active_edges, empty_offsets, pass_field);
            } else if (field_coupling) {
                const bool split_window = (n_own < n_act);
                run_tile_v4_tile_transitions(
                    cursor,
                    {"r0_forward", "gemm_r0_forward", "m0_forward",
                     "gemm_h1_product_forward", "field_composition",
                     "gemm_h1_linear_up_forward", "readout_scalar_forward"},
                    false, n_act, active_edges, empty_offsets, pass_field);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_m0_scalar_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act) * channels)),
                    Precision(0));

                run_tile_v4_tile_transitions(
                    cursor,
                    {"r1_forward", "gemm_a1_forward", "m1_forward", "readout"},
                    split_window, n_own, actual_owned_edges,
                    state.owned_offsets_host, pass_field);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_h1_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act) * hidden * channels)),
                    Precision(0));
                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_density_dot1,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act))),
                    Precision(0));

                run_tile_v4_tile_transitions(
                    cursor,
                    {"m1_reverse", "gemm_a1_reverse", "r1_reverse"},
                    split_window, n_own, actual_owned_edges,
                    state.owned_offsets_host, pass_field);

                run_tile_v4_tile_transitions(
                    cursor,
                    {"gemm_h1_linear_up_reverse",
                     "readout_scalar_adjoint_injection",
                     "field_reverse"},
                    false, n_act, active_edges, empty_offsets, pass_field);

                if (run_full_reverse) {
                    run_tile_v4_tile_transitions(
                        cursor,
                        {"gemm_h1_product_reverse", "m0_reverse",
                         "gemm_r0_reverse", "r0_reverse"},
                        false, n_act, active_edges, empty_offsets, pass_field);
                }
            } else {
                const bool split_window = (n_own < n_act);
                run_tile_v4_tile_transitions(
                    cursor,
                    {"r0_forward", "gemm_r0_forward", "m0_forward", "gemm_h1_forward"},
                    false, n_act, active_edges, empty_offsets, pass_field);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_m0_scalar_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act) * channels)),
                    Precision(0));

                run_tile_v4_tile_transitions(
                    cursor,
                    {"r1_forward", "gemm_a1_forward", "m1_forward", "readout"},
                    split_window, n_own, actual_owned_edges,
                    state.owned_offsets_host, pass_field);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_h1_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act) * hidden * channels)),
                    Precision(0));
                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        foundation_pipeline_density_dot1,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(n_act))),
                    Precision(0));

                run_tile_v4_tile_transitions(
                    cursor,
                    {"m1_reverse", "gemm_a1_reverse", "r1_reverse"},
                    split_window, n_own, actual_owned_edges,
                    state.owned_offsets_host, pass_field);

                run_tile_v4_tile_transitions(
                    cursor,
                    {"gemm_h1_reverse", "m0_reverse", "gemm_r0_reverse", "r0_reverse"},
                    false, n_act, active_edges, empty_offsets, pass_field);
            }
        };

        // Base-field pass: energy, forces, stress, and base field adjoint.
        run_one_pass(base_field_view, /*run_full_reverse=*/true);

        // Scatter owned tile site energies into global_node_energies via
        // NVCC-safe free helper (no KOKKOS_LAMBDA inside a host lambda).
        scatter_tile_v4_node_energies(
            execution_space, n_own, tile_local_to_global,
            node_energies, global_node_energies);

        fold_tile_v4_tile_outputs(
            n_own,
            n_act,
            active_edges,
            A0_scaled,
            (num_interactions == 2) && A1_scaled,
            volume,
            tile_local_to_global,
            global_atom_forces,
            global_stress);

        if (field_coupling) {
            accumulate_tile_v4_field_adj(
                execution_space, electric_field_adj, global_field_adj, 0);
            if (compute_responses) {
                const double inv_two_step =
                    1.0 / (2.0 * options.response_field_step);
                for (int axis = 0; axis < 3; ++axis) {
                    for (int s_idx = 0; s_idx < 2; ++s_idx) {
                        const int slot = 1 + 2 * axis + s_idx;
                        const double sign = (s_idx == 0) ? 1.0 : -1.0;
                        const Kokkos::View<const double*> probe_field =
                            Kokkos::subview(
                                device_fields,
                                Kokkos::make_pair(
                                    3u * static_cast<std::size_t>(slot),
                                    3u * static_cast<std::size_t>(slot) + 3u));
                        run_one_pass(probe_field, compute_becs);
                        if (compute_polarizability) {
                            accumulate_tile_v4_field_adj(
                                execution_space, electric_field_adj,
                                global_field_adj, slot);
                        }
                        if (compute_becs) {
                            fold_tile_v4_tile_becs(
                                n_own,
                                n_act,
                                active_edges,
                                A0_scaled,
                                A1_scaled,
                                axis,
                                sign * inv_two_step,
                                tile_local_to_global,
                                global_becs);
                        }
                    }
                }
            }
        }

        peak_workspace = std::max(peak_workspace, tile_v4_current_workspace_bytes());
    };

    if (cache_hit) {
        ++tile_v4_topology_cache_hits;
        const auto& c = state.single_tile_cache;
        num_tiles_run = 1;
        max_owned = static_cast<std::size_t>(c.num_owned);
        max_active = static_cast<std::size_t>(c.num_active);
        max_features = static_cast<std::size_t>(c.num_features);
        max_edges = static_cast<std::size_t>(c.num_total_edges);
        refresh_tile_v4_single_tile_geometry(
            positions, 0, tile_xyz, tile_radii, tile_local_to_global);
        execute_loaded_tile(
            c.num_owned, c.num_active, c.num_total_edges,
            c.num_owned_edges, c.tile_first_neigh, true);
    } else if (single_tile_eligible) {
        ++tile_v4_topology_cache_misses;
        const double skin = std::min(0.4, 0.1 * r_cut);
        num_tiles_run = 1;
        const std::span<const int> owned_slice(
            state.partition.ordered_atoms.data(), num_atoms);
        auto& tile = state.tile_buf[0];
        state.tile_scratch[0].prepare(num_atoms);
        if (alchemical_active) {
            symmetrix::spatial_tiles::build_spatial_tile_graph(
                state.cell_list, owned_slice, num_interactions,
                state.tile_scratch[0], state.phys_tile_buf[0],
                /*record_shifts=*/true, /*allow_parallel=*/true);
            symmetrix::spatial_tiles::expand_spatial_tile_graph_alchemical(
                state.phys_tile_buf[0], alchemical_desc, tile);
        } else if (use_device_search) {
            state.device_search.prepare(
                execution_space, state.cell_list, /*record_shifts=*/true,
                /*strict_budget=*/false);
            state.device_search.begin_tile(execution_space, /*record_shifts=*/true);
            symmetrix::spatial_tiles::build_spatial_tile_graph(
                state.cell_list, owned_slice, num_interactions,
                state.tile_scratch[0], tile, /*record_shifts=*/true,
                /*allow_parallel=*/false, &state.device_search);
        } else {
            symmetrix::spatial_tiles::build_spatial_tile_graph(
                state.cell_list, owned_slice, num_interactions,
                state.tile_scratch[0], tile, /*record_shifts=*/true,
                /*allow_parallel=*/true);
        }

        max_owned = static_cast<std::size_t>(tile.num_owned);
        max_active = static_cast<std::size_t>(tile.num_active);
        max_features = static_cast<std::size_t>(tile.num_features);
        max_edges = static_cast<std::size_t>(tile.num_total_edges);

        // Upload cell and full single-tile graph (including shifts).
        state.wait_staging_slot(execution_space, 0);
        Kokkos::View<double*> cell_sub;
        upload_pinned_to_subview(
            execution_space, state.global_cell, state.pin_cell[0],
            cell_sub, cell.data(), cell.size(), false,
            "tile_v4 global cell", "tile_v4 pin global cell");
        load_tile_v4_tile_graph(
            tile, 0, /*upload_shifts=*/true, tile_xyz, tile_radii,
            tile_local_to_global,
            use_device_search ? &state.device_search : nullptr);

        execute_loaded_tile(
            tile.num_owned, tile.num_active, tile.num_total_edges,
            tile.num_owned_edges, tile.first_neigh, true);

        // Commit exact Verlet-skin cache metadata.
        auto& c = state.single_tile_cache;
        c.valid = true;
        c.alchemical_active = alchemical_active;
        c.num_atoms = num_atoms;
        c.num_interactions = num_interactions;
        c.skin = skin;
        c.num_owned = tile.num_owned;
        c.num_active = tile.num_active;
        c.num_features = tile.num_features;
        c.num_owned_edges = tile.num_owned_edges;
        c.num_total_edges = tile.num_total_edges;
        std::copy(cell.begin(), cell.end(), c.ref_cell.begin());
        for (int i = 0; i < 3; ++i)
            c.ref_pbc[i] = (pbc[i] != 0) ? 1 : 0;
        c.ref_positions.assign(positions.begin(), positions.end());
        c.ref_types.assign(node_types_in.begin(), node_types_in.end());
        if (alchemical_active) {
            c.ref_atom_virtual_offsets.assign(
                options.atom_virtual_offsets.begin(),
                options.atom_virtual_offsets.end());
            c.ref_virtual_types.assign(
                options.virtual_types.begin(), options.virtual_types.end());
            c.ref_virtual_slots.assign(
                options.virtual_slots.begin(), options.virtual_slots.end());
            c.ref_slot_weights.assign(
                options.slot_weights.begin(), options.slot_weights.end());
        } else {
            c.ref_atom_virtual_offsets.clear();
            c.ref_virtual_types.clear();
            c.ref_virtual_slots.clear();
            c.ref_slot_weights.clear();
        }
        c.row_group_offsets = tile.row_group_offsets;
        c.row_group_types = tile.row_group_types;
        c.tile_node_types = tile.node_types;
        c.tile_first_neigh = tile.first_neigh;
    } else if (multi_tile_cache_hit) {
        // Multi-tile device Verlet-skin cache hit: upload only 3*N positions,
        // then refresh geometry, prune inactive inner-halo receivers, and
        // compact active edges per tile 100% on device.
        ++tile_v4_topology_cache_hits;
        const std::size_t n_tiles = state.multi_tile_cache.tiles.size();
        num_tiles_run = n_tiles;

        state.wait_staging_slot(execution_space, 0);
        Kokkos::View<double*> pos_sub;
        upload_pinned_to_subview(
            execution_space, state.global_positions, state.pin_positions[0],
            pos_sub, positions.data(), positions.size(), false,
            "tile_v4 global positions", "tile_v4 pin global positions");
        state.record_staging_slot(execution_space, 0);

        const std::vector<int> empty_first_neigh;
        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const auto& ct = state.multi_tile_cache.tiles[tile_idx];
            if (ct.num_owned <= 0)
                continue;
            int active_edges = 0;
            int owned_edges = 0;
            refresh_tile_v4_multi_tile_verlet_tile(
                tile_idx, pos_sub, tile_xyz, tile_radii, tile_local_to_global,
                active_edges, owned_edges);
            max_owned = std::max(max_owned, static_cast<std::size_t>(ct.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(ct.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(ct.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(active_edges));
            execute_loaded_tile(
                ct.num_owned, ct.num_active, active_edges, owned_edges,
                empty_first_neigh, /*has_skin=*/false);
        }
    } else if (multi_tile_verlet_eligible) {
        // Multi-tile device Verlet-skin rebuild: build candidate tiles at
        // r_cut + skin on device, cache compact candidate views per tile,
        // and execute via the exact on-device filter/prune/compact path.
        ++tile_v4_topology_cache_misses;
        const std::size_t n_tiles = state.partition.num_tiles();
        num_tiles_run = n_tiles;
        state.tile_scratch[0].prepare(num_atoms);
        state.multi_tile_cache.clear();
        state.multi_tile_cache.tiles.resize(n_tiles);

        state.wait_staging_slot(execution_space, 0);
        Kokkos::View<double*> cell_sub;
        Kokkos::View<double*> pos_sub;
        upload_pinned_to_subview(
            execution_space, state.global_cell, state.pin_cell[0],
            cell_sub, cell.data(), cell.size(), false,
            "tile_v4 global cell", "tile_v4 pin global cell");
        upload_pinned_to_subview(
            execution_space, state.global_positions, state.pin_positions[0],
            pos_sub, positions.data(), positions.size(), false,
            "tile_v4 global positions", "tile_v4 pin global positions");
        state.record_staging_slot(execution_space, 0);

        state.device_search.prepare(
            execution_space, state.cell_list, /*record_shifts=*/true,
            /*strict_budget=*/false);

        const std::vector<int> empty_first_neigh;
        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const std::size_t begin = state.partition.tile_offsets[tile_idx];
            const std::size_t end = state.partition.tile_offsets[tile_idx + 1];
            const std::span<const int> owned_slice(
                state.partition.ordered_atoms.data() + begin, end - begin);
            auto& tile = state.tile_buf[0];
            state.device_search.begin_tile(execution_space, /*record_shifts=*/true);
            symmetrix::spatial_tiles::build_spatial_tile_graph(
                state.cell_list, owned_slice, num_interactions,
                state.tile_scratch[0], tile, /*record_shifts=*/true,
                /*allow_parallel=*/false, &state.device_search);
            if (tile.num_owned <= 0)
                continue;

            load_tile_v4_tile_graph(
                tile, 0, /*upload_shifts=*/false, tile_xyz, tile_radii,
                tile_local_to_global, &state.device_search);

            // Snapshot immutable candidate topology for this tile on device.
            auto& ct = state.multi_tile_cache.tiles[tile_idx];
            ct.num_owned = tile.num_owned;
            ct.num_active = tile.num_active;
            ct.num_features = tile.num_features;
            ct.num_owned_edges = tile.num_owned_edges;
            ct.num_total_edges = tile.num_total_edges;
            ct.row_group_offsets = tile.row_group_offsets;
            ct.row_group_types = tile.row_group_types;
            ct.tile_node_types = tile.node_types;
            const std::size_t n_act_sz = static_cast<std::size_t>(tile.num_active);
            const std::size_t n_feat_sz = static_cast<std::size_t>(tile.num_features);
            const std::size_t n_cand_sz = static_cast<std::size_t>(tile.num_total_edges);
            ct.d_local_to_global = Kokkos::View<int*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet l2g")),
                n_feat_sz);
            ct.d_node_types = Kokkos::View<int*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet nt")),
                n_act_sz);
            ct.d_feature_types = Kokkos::View<int*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet ft")),
                n_feat_sz);
            ct.d_cand_first_neigh = Kokkos::View<int*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet cfn")),
                n_act_sz);
            ct.d_cand_num_neigh = Kokkos::View<int*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet cnn")),
                n_act_sz);
            Kokkos::deep_copy(execution_space, ct.d_local_to_global, tile_local_to_global);
            Kokkos::deep_copy(execution_space, ct.d_node_types, execution_prepared_node_types);
            Kokkos::deep_copy(execution_space, ct.d_feature_types, execution_prepared_feature_types);
            Kokkos::deep_copy(execution_space, ct.d_cand_first_neigh, streamed_first_neigh);
            Kokkos::deep_copy(execution_space, ct.d_cand_num_neigh, execution_prepared_num_neigh);
            if (n_cand_sz > 0) {
                ct.d_cand_receivers = Kokkos::View<int*>(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet crec")),
                    n_cand_sz);
                ct.d_cand_sources = Kokkos::View<int*>(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet csrc")),
                    n_cand_sz);
                ct.d_cand_source_types = Kokkos::View<int*>(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet cstype")),
                    n_cand_sz);
                ct.d_cand_shifts = Kokkos::View<int*>(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile_v4 verlet cshift")),
                    3u * n_cand_sz);
                Kokkos::deep_copy(
                    execution_space, ct.d_cand_receivers,
                    state.device_search.edge_receivers_view(n_cand_sz));
                Kokkos::deep_copy(
                    execution_space, ct.d_cand_sources,
                    execution_prepared_neigh_indices);
                Kokkos::deep_copy(
                    execution_space, ct.d_cand_source_types,
                    execution_prepared_neigh_types);
                Kokkos::deep_copy(
                    execution_space, ct.d_cand_shifts,
                    state.device_search.edge_shifts_view(n_cand_sz));
            }

            int active_edges = 0;
            int owned_edges = 0;
            refresh_tile_v4_multi_tile_verlet_tile(
                tile_idx, pos_sub, tile_xyz, tile_radii, tile_local_to_global,
                active_edges, owned_edges);
            max_owned = std::max(max_owned, static_cast<std::size_t>(ct.num_owned));
            max_active = std::max(max_active, static_cast<std::size_t>(ct.num_active));
            max_features = std::max(max_features, static_cast<std::size_t>(ct.num_features));
            max_edges = std::max(max_edges, static_cast<std::size_t>(active_edges));
            execute_loaded_tile(
                ct.num_owned, ct.num_active, active_edges, owned_edges,
                empty_first_neigh, /*has_skin=*/false);
        }

        // Commit multi-tile Verlet cache metadata after all tiles succeed.
        auto& mc = state.multi_tile_cache;
        mc.valid = true;
        mc.num_atoms = num_atoms;
        mc.num_interactions = num_interactions;
        mc.tile_atoms = resolved_tile_atoms;
        mc.skin = tile_v4_neighbor_skin;
        std::copy(cell.begin(), cell.end(), mc.ref_cell.begin());
        for (int i = 0; i < 3; ++i)
            mc.ref_pbc[i] = (pbc[i] != 0) ? 1 : 0;
        mc.ref_positions.assign(positions.begin(), positions.end());
        mc.ref_types.assign(node_types_in.begin(), node_types_in.end());
    } else if (use_device_search) {
        // Multi-tile device spatial search (used for neighbor_skin == 0,
        // memory-budgeted runs, MACEField, and multi-rank LAMMPS MPI ghosts).
        ++tile_v4_topology_cache_misses;
        const std::size_t n_tiles = state.partition.num_tiles();
        num_tiles_run = n_tiles;
        state.tile_scratch[0].prepare(num_atoms);
        state.device_search.prepare(
            execution_space, state.cell_list, /*record_shifts=*/false,
            /*strict_budget=*/(memory_budget_bytes > 0));

        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const std::size_t begin = state.partition.tile_offsets[tile_idx];
            const std::size_t end = state.partition.tile_offsets[tile_idx + 1];
            const std::span<const int> owned_slice(
                state.partition.ordered_atoms.data() + begin, end - begin);
            auto& tile = state.tile_buf[0];
            state.device_search.begin_tile(execution_space, /*record_shifts=*/false);
            symmetrix::spatial_tiles::build_spatial_tile_graph(
                state.cell_list, owned_slice, num_interactions,
                state.tile_scratch[0], tile, /*record_shifts=*/false,
                /*allow_parallel=*/false, &state.device_search);
            if (tile.num_owned > 0) {
                max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
                max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
                max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
                max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));

                load_tile_v4_tile_graph(
                    tile, 0, /*upload_shifts=*/false,
                    tile_xyz, tile_radii, tile_local_to_global,
                    &state.device_search);
                execute_loaded_tile(
                    tile.num_owned, tile.num_active, tile.num_total_edges,
                    tile.num_owned_edges, tile.first_neigh, false);
            }
        }
    } else {
        // Multi-tile (or memory-budgeted) streaming with double-buffered
        // producer/consumer overlap: while the GPU executes tile t, a
        // background CPU thread constructs tile t + 1 into the alternate buffer.
        ++tile_v4_topology_cache_misses;
        const std::size_t n_tiles = state.partition.num_tiles();
        num_tiles_run = n_tiles;
        state.tile_scratch[0].prepare(num_atoms);
        if (n_tiles > 1)
            state.tile_scratch[1].prepare(num_atoms);

        auto build_tile_into = [&](const std::size_t idx, const bool allow_par) {
            const std::size_t begin = state.partition.tile_offsets[idx];
            const std::size_t end = state.partition.tile_offsets[idx + 1];
            const std::span<const int> owned_slice(
                state.partition.ordered_atoms.data() + begin, end - begin);
            const std::size_t buf_slot = idx & 1u;
            if (alchemical_active) {
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, num_interactions,
                    state.tile_scratch[buf_slot], state.phys_tile_buf[buf_slot],
                    /*record_shifts=*/false, allow_par);
                symmetrix::spatial_tiles::expand_spatial_tile_graph_alchemical(
                    state.phys_tile_buf[buf_slot], alchemical_desc,
                    state.tile_buf[buf_slot]);
            } else {
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, num_interactions,
                    state.tile_scratch[buf_slot], state.tile_buf[buf_slot],
                    /*record_shifts=*/false, allow_par);
            }
        };

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (n_tiles > 0)
            build_tile_into(0, /*allow_par=*/true);

        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            ScopedProducerThread next_producer;
            if (tile_idx + 1 < n_tiles) {
                const std::size_t next_idx = tile_idx + 1;
                next_producer.worker = std::thread([&, next_idx]() {
                    try {
                        build_tile_into(next_idx, /*allow_par=*/true);
                    } catch (...) {
                        next_producer.error = std::current_exception();
                    }
                });
            }

            const std::size_t buf_slot = tile_idx & 1u;
            const auto& tile = state.tile_buf[buf_slot];
            if (tile.num_owned > 0) {
                max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
                max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
                max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
                max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));

                load_tile_v4_tile_graph(
                    tile, buf_slot, /*upload_shifts=*/false,
                    tile_xyz, tile_radii, tile_local_to_global);
                execute_loaded_tile(
                    tile.num_owned, tile.num_active, tile.num_total_edges,
                    tile.num_owned_edges, tile.first_neigh, false);
            }
            next_producer.join();
        }
#else
        // On host OpenMP builds, build each tile directly before executing it
        // to avoid oversubscribing CPU cores against Kokkos OpenMP kernels.
        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            build_tile_into(tile_idx, /*allow_par=*/true);
            const std::size_t buf_slot = tile_idx & 1u;
            const auto& tile = state.tile_buf[buf_slot];
            if (tile.num_owned > 0) {
                max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
                max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
                max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
                max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));

                load_tile_v4_tile_graph(
                    tile, buf_slot, /*upload_shifts=*/false,
                    tile_xyz, tile_radii, tile_local_to_global);
                execute_loaded_tile(
                    tile.num_owned, tile.num_active, tile.num_total_edges,
                    tile.num_owned_edges, tile.first_neigh, false);
            }
        }
#endif
    }

    // Single-fence pinned D2H readback of all outputs.
    ensure_pinned_storage(
        state.pin_out_energies, num_owned, false, "tile_v4 pin out energies");
    ensure_pinned_storage(
        state.pin_out_forces, 3 * num_atoms, false, "tile_v4 pin out forces");
    ensure_pinned_storage(
        state.pin_out_stress, 9, false, "tile_v4 pin out stress");
    auto out_e_host = Kokkos::subview(
        state.pin_out_energies, Kokkos::make_pair(std::size_t(0), num_owned));
    auto out_f_host = Kokkos::subview(
        state.pin_out_forces, Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
    auto out_s_host = Kokkos::subview(
        state.pin_out_stress, Kokkos::make_pair(std::size_t(0), std::size_t(9)));
    Kokkos::deep_copy(execution_space, out_e_host, global_node_energies);
    Kokkos::deep_copy(execution_space, out_f_host, global_atom_forces);
    Kokkos::deep_copy(execution_space, out_s_host, global_stress);
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_field_host;
    Kokkos::View<double*, Kokkos::SharedHostPinnedSpace> out_becs_host;
    if (field_coupling) {
        ensure_pinned_storage(
            state.pin_out_field_adj, 21, false, "tile_v4 pin out field adj");
        out_field_host = Kokkos::subview(
            state.pin_out_field_adj, Kokkos::make_pair(std::size_t(0), std::size_t(21)));
        Kokkos::deep_copy(execution_space, out_field_host, global_field_adj);
        // Publish the completed global base field adjoint into the non-aliasing
        // electric_field_adj view before the single completion fence.
        Kokkos::deep_copy(
            execution_space,
            electric_field_adj,
            Kokkos::subview(
                global_field_adj, Kokkos::make_pair(std::size_t(0), std::size_t(3))));
        if (compute_becs) {
            ensure_pinned_storage(
                state.pin_out_becs, 9 * num_atoms, false, "tile_v4 pin out becs");
            out_becs_host = Kokkos::subview(
                state.pin_out_becs, Kokkos::make_pair(std::size_t(0), 9 * num_atoms));
            Kokkos::deep_copy(execution_space, out_becs_host, global_becs);
        }
    }
    execution_space.fence("tile-v4 evaluation complete");
    state.clear_pending_events();

    node_energies = global_node_energies;
    atom_forces = global_atom_forces;
    stress_tensor = global_stress;
    guard.committed = true;

    tile_v4_last_system_atoms = num_owned;
    tile_v4_last_tile_atoms = resolved_tile_atoms;
    tile_v4_last_tile_count = num_tiles_run;
    tile_v4_last_max_tile_owned = max_owned;
    tile_v4_last_max_tile_active_nodes = max_active;
    tile_v4_last_max_tile_feature_nodes = max_features;
    tile_v4_last_max_tile_edges = max_edges;
    tile_v4_last_workspace_peak_bytes = peak_workspace;
    std::size_t extra_persistent_doubles = 0;
    if (field_coupling) {
        extra_persistent_doubles += 42u;
        if (compute_becs)
            extra_persistent_doubles += 9u * num_atoms;
    }
    tile_v4_last_persistent_bytes = checked_tile_v4_add(
        checked_tile_v4_add(
            state.cell_list.persistent_bytes(),
            state.tile_scratch[0].bytes()),
        checked_tile_v4_mul(
            num_owned + 3u * num_atoms + 9u + extra_persistent_doubles,
            sizeof(double)));
    foundation_pipeline_workspace_bytes = peak_workspace;

    FoundationPipelineReducedResult result;
    result.node_energies.assign(out_e_host.data(), out_e_host.data() + num_owned);
    result.atom_forces.assign(out_f_host.data(), out_f_host.data() + 3 * num_atoms);
    result.stress.assign(out_s_host.data(), out_s_host.data() + 9);
    if (field_coupling) {
        result.electric_field_adj.assign(
            out_field_host.data(), out_field_host.data() + 3);
        result.polarization.resize(3);
        for (int c = 0; c < 3; ++c) {
            result.polarization[static_cast<std::size_t>(c)] =
                -result.electric_field_adj[static_cast<std::size_t>(c)]
                / resolved_field_volume;
        }
        if (compute_polarizability) {
            result.polarizability.resize(9);
            const double denom =
                2.0 * options.response_field_step * options.eps0 * resolved_field_volume;
            for (int axis = 0; axis < 3; ++axis) {
                const std::size_t plus_base =
                    3u * static_cast<std::size_t>(1 + 2 * axis);
                const std::size_t minus_base =
                    3u * static_cast<std::size_t>(2 + 2 * axis);
                for (int comp = 0; comp < 3; ++comp) {
                    const double adj_plus =
                        out_field_host(plus_base + static_cast<std::size_t>(comp));
                    const double adj_minus =
                        out_field_host(minus_base + static_cast<std::size_t>(comp));
                    result.polarizability[static_cast<std::size_t>(3 * comp + axis)] =
                        -(adj_plus - adj_minus) / denom;
                }
            }
        }
        if (compute_becs) {
            result.becs.assign(
                out_becs_host.data(), out_becs_host.data() + 9 * num_atoms);
        }
    }
    return result;
}

template <typename Precision>
symmetrix::foundation_pipeline::FoundationPipelineReducedResult
MACELESKokkos<Precision>::compute_tile_v4_les_evaluation(
    const std::span<const double> positions,
    const std::span<const int> node_types_in,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const std::int64_t tile_atoms,
    const double volume,
    const std::size_t memory_budget_bytes)
{
    using namespace symmetrix::foundation_pipeline;
    using namespace symmetrix::spatial_tiles;
    this->validate_tile_v4_admission(true, volume, pbc);
    if (!les_.parameters || !les_.monopole)
        throw std::logic_error(
            "tile-v4 MACELES evaluation requires configured LES parameters "
            "and monopole evaluator.");

    auto& state = this->ensure_tile_v4_state();
    const std::size_t num_atoms = node_types_in.size();
    const int num_species = static_cast<int>(this->atomic_numbers_host.size());
    const auto execution_space = this->factorized_execution_space;
    using execution_space_type = std::remove_cv_t<decltype(execution_space)>;

    if (num_atoms == 0) {
        symmetrix::spatial_tiles::build_spatial_cell_list_into(
            positions, node_types_in, cell, pbc, this->r_cut, num_species,
            state.cell_list);
        FoundationPipelineReducedResult empty;
        empty.stress.assign(9, 0.0);
        les_.charge_active_nodes = 0;
        les_.energy = 0.0;
        les_.results_ready = true;
        this->tile_v4_last_system_atoms = 0;
        this->tile_v4_last_tile_count = 0;
        this->tile_v4_last_tile_atoms = 0;
        this->tile_v4_last_max_tile_owned = 0;
        this->tile_v4_last_max_tile_active_nodes = 0;
        this->tile_v4_last_max_tile_feature_nodes = 0;
        this->tile_v4_last_max_tile_edges = 0;
        this->tile_v4_last_workspace_peak_bytes = 0;
        this->tile_v4_last_persistent_bytes = state.cell_list.persistent_bytes();
        return empty;
    }

    // Configure LES geometry and prepare active species tables ONCE.
    this->set_les_geometry(positions, cell, pbc);
    this->prepare_tile_v4_active_types(node_types_in);

    struct TileV4LesStateGuard {
        MACELESKokkos& eval;
        Kokkos::View<double*> saved_node_energies;
        bool committed = false;
        ~TileV4LesStateGuard()
        {
            eval.foundation_pipeline_tile_row_begin = 0;
            eval.foundation_pipeline_tile_row_count = -1;
            eval.foundation_pipeline_tile_edge_begin = 0;
            eval.foundation_pipeline_tile_edge_count = -1;
            eval.foundation_pipeline_tile_offsets_host.clear();
            eval.foundation_pipeline_tile_carving = false;
            eval.foundation_pipeline_tiled_walk_folds = false;
            eval.foundation_tile_v4_active = false;
            eval.foundation_tile_v4_tile_has_skin = false;
            eval.invalidate_factorized_prepared_graph();
            eval.factorized_schedule_dirty = true;
            eval.foundation_pipeline_graph_generation = 0;
            eval.foundation_pipeline_active_stream_valid = false;
            if (!committed)
                eval.node_energies = saved_node_energies;
        }
    } guard{*this, this->node_energies, false};

    this->foundation_tile_v4_active = true;
    this->foundation_pipeline_tiled_walk_folds = true;
    this->foundation_pipeline_plan_id = "foundation-pipeline-v4-tiled";

    const auto search_mode = symmetrix::spatial_tiles::resolve_spatial_search_mode();
    const bool use_device_search =
        (search_mode == symmetrix::spatial_tiles::SpatialSearchMode::device);
    this->tile_v4_spatial_search_backend = use_device_search ? "device" : "host";

    const std::int64_t num_atoms_i64 = static_cast<std::int64_t>(num_atoms);
    const bool single_tile_eligible = (memory_budget_bytes == 0)
        && ((tile_atoms > 0 && tile_atoms >= num_atoms_i64)
            || (tile_atoms == 0 && kDefaultTileV4AutoTileAtoms >= num_atoms_i64));
    const bool cache_hit = single_tile_eligible
        && this->tile_v4_workspace_owned
        && this->tile_v4_workspace_reuse_adjoints == this->use_foundation_adjoint_reuse()
        && state.single_tile_cache_matches(
            positions, node_types_in, cell, pbc, this->num_interactions);

    std::int64_t resolved_tile_atoms = num_atoms_i64;
    if (!cache_hit) {
        if (single_tile_eligible) {
            const double skin = std::min(0.4, 0.1 * this->r_cut);
            symmetrix::spatial_tiles::build_spatial_cell_list_into(
                positions, node_types_in, cell, pbc, this->r_cut + skin,
                num_species, state.cell_list);
            resolved_tile_atoms = num_atoms_i64;
            symmetrix::spatial_tiles::partition_spatial_morton_tiles_into(
                state.cell_list, resolved_tile_atoms, state.partition);
        } else {
            symmetrix::spatial_tiles::build_spatial_cell_list_into(
                positions, node_types_in, cell, pbc, this->r_cut, num_species,
                state.cell_list);
            const auto [per_node_bytes, per_edge_bytes] =
                this->tile_v4_per_unit_workspace_bytes();
            resolved_tile_atoms = symmetrix::spatial_tiles::plan_spatial_tile_atoms(
                state.cell_list, this->num_interactions, per_node_bytes,
                per_edge_bytes, tile_atoms, memory_budget_bytes,
                kDefaultTileV4AutoTileAtoms);
            symmetrix::spatial_tiles::partition_spatial_morton_tiles_into(
                state.cell_list, resolved_tile_atoms, state.partition);
            state.single_tile_cache.valid = false;
        }
    }

    const bool workspace_reset =
        this->maybe_reset_tile_v4_workspace(resolved_tile_atoms, memory_budget_bytes);

    const int channels = this->num_channels;
    const std::size_t channels_sz = static_cast<std::size_t>(channels);
    const std::size_t hidden = static_cast<std::size_t>(std::max(this->num_LM, 1));
    const std::size_t tile_cap = static_cast<std::size_t>(resolved_tile_atoms);

    // Persistent high-water global outputs.
    ensure_dev_storage(
        execution_space, state.global_node_energies, num_atoms, false,
        "tile_v4 les global node energies");
    ensure_dev_storage(
        execution_space, state.global_atom_forces, 3 * num_atoms, false,
        "tile_v4 les global atom forces");
    ensure_dev_storage(
        execution_space, state.global_stress, 9, false, "tile_v4 les global stress");
    auto global_node_energies = Kokkos::subview(
        state.global_node_energies, Kokkos::make_pair(std::size_t(0), num_atoms));
    auto global_atom_forces = Kokkos::subview(
        state.global_atom_forces, Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
    auto global_stress = Kokkos::subview(
        state.global_stress, Kokkos::make_pair(std::size_t(0), std::size_t(9)));
    Kokkos::deep_copy(execution_space, global_node_energies, 0.0);
    Kokkos::deep_copy(execution_space, global_atom_forces, 0.0);
    Kokkos::deep_copy(execution_space, global_stress, 0.0);

    // High-water LES buffers: system-sized scalar outputs (latent_charges,
    // charge_readout_1/2 in global atom order) and strictly O(B * C) tile-sized
    // staged_h2 and charge_readout_2_gradient (zero steady-state reallocs).
    bool les_reallocated = false;
    if (les_.latent_charges.extent(0) != num_atoms) {
        Kokkos::realloc(
            Kokkos::WithoutInitializing, les_.latent_charges, num_atoms);
        les_reallocated = true;
    }
    if (les_.charge_readout_1.extent(0) != num_atoms) {
        Kokkos::realloc(
            Kokkos::WithoutInitializing, les_.charge_readout_1, num_atoms);
        les_reallocated = true;
    }
    if (les_.charge_readout_2.extent(0) != num_atoms) {
        Kokkos::realloc(
            Kokkos::WithoutInitializing, les_.charge_readout_2, num_atoms);
        les_reallocated = true;
    }
    if (workspace_reset
        || les_.staged_h2.extent(0) < tile_cap
        || les_.staged_h2.extent(0) > 2 * tile_cap) {
        Kokkos::realloc(
            Kokkos::WithoutInitializing, les_.staged_h2, tile_cap, channels);
        Kokkos::realloc(
            Kokkos::WithoutInitializing, les_.charge_readout_2_gradient,
            tile_cap, channels);
        les_reallocated = true;
    }
    ensure_dev_storage(
        execution_space, state.tile_les_q1, tile_cap,
        memory_budget_bytes > 0, "tile_v4 tile les q1");
    ensure_dev_storage(
        execution_space, state.tile_les_q2, tile_cap,
        memory_budget_bytes > 0, "tile_v4 tile les q2");
    les_.charge_active_nodes = static_cast<int>(num_atoms);
    if (les_reallocated)
        ++les_.charge_workspace_replacements;

    Kokkos::View<double*> tile_xyz;
    Kokkos::View<double*> tile_radii;
    Kokkos::View<int*> tile_local_to_global;

    std::size_t max_owned = 0;
    std::size_t max_active = 0;
    std::size_t max_features = 0;
    std::size_t max_edges = 0;
    std::size_t peak_workspace = 0;
    std::size_t num_tiles_run = 0;
    const std::vector<std::int32_t> empty_offsets;

    auto compute_owned_offsets = [&](
        const int n_own,
        const int n_act,
        const int n_edges_cand,
        const int n_own_edges_cand,
        const std::vector<int>& first_neigh_host,
        const bool has_skin) -> int {
        state.owned_offsets_host.clear();
        if (n_own >= n_act)
            return static_cast<int>(this->foundation_pipeline_active_compact_edges);
        if (!has_skin
            && this->foundation_pipeline_active_compact_edges == n_edges_cand) {
            state.owned_offsets_host.resize(static_cast<std::size_t>(n_own) + 1);
            for (int r = 0; r < n_own; ++r)
                state.owned_offsets_host[static_cast<std::size_t>(r)] =
                    first_neigh_host[static_cast<std::size_t>(r)];
            state.owned_offsets_host[static_cast<std::size_t>(n_own)] =
                n_own_edges_cand;
            return n_own_edges_cand;
        }
        auto host_off = Kokkos::create_mirror_view(
            Kokkos::HostSpace(),
            Kokkos::subview(
                this->foundation_pipeline_receiver_offsets,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(n_own) + 1)));
        Kokkos::deep_copy(
            execution_space, host_off,
            Kokkos::subview(
                this->foundation_pipeline_receiver_offsets,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(n_own) + 1)));
        execution_space.fence("tile-v4 LES owned receiver offsets");
        state.owned_offsets_host.assign(
            host_off.data(),
            host_off.data() + static_cast<std::size_t>(n_own) + 1);
        return state.owned_offsets_host.back();
    };

    auto reconstruct_tile_h2 = [&](const int n_own) {
        reconstruct_tile_v4_les_h2(
            execution_space, n_own, channels,
            this->foundation_pipeline_m0,
            this->foundation_pipeline_m1,
            this->execution_prepared_node_types,
            this->h1_affine_v4()
                ? this->H2_weights_for_M0 : this->H2_weights_for_H1,
            this->H2_weights_for_M1,
            les_.staged_h2);
    };

    auto measure_tile_workspace = [&]() -> std::size_t {
        const std::size_t les_tile_bytes = sizeof(double) * (
            state.tile_les_q1.size()
            + state.tile_les_q2.size()
            + les_.staged_h2.size()
            + les_.charge_readout_2_gradient.size())
            + les_.readout_2.workspace_bytes();
        return checked_tile_v4_add(
            this->tile_v4_current_workspace_bytes(), les_tile_bytes);
    };

    auto inject_charge_adjoints = [&](const int n_own) {
        if (!les_.charge_adjoint_accumulation_enabled)
            return;
        inject_tile_v4_les_charge_adjoints(
            execution_space, n_own, channels,
            this->foundation_pipeline_m0_scalar_adj,
            this->foundation_pipeline_m1_adj,
            this->h1_affine_v4()
                ? this->H2_weights_for_M0 : this->H2_weights_for_H1,
            this->H2_weights_for_M1,
            les_.charge_adjoints,
            les_.charge_readout_2_gradient,
            les_.readout_1_weights,
            this->execution_prepared_node_types,
            tile_local_to_global,
            les_.parameters->output_scale);
    };

    auto run_global_electrostatic_barrier = [&]() {
        const auto lr_result = les_.periodic
            ? les_.monopole->compute_periodic_device(
                execution_space, les_.latent_charges, les_.positions, num_atoms)
            : les_.monopole->compute_nonperiodic_device(
                execution_space, les_.latent_charges, les_.positions, num_atoms);
        les_.atomic_energies = lr_result.atomic_energies;
        les_.energy_device = lr_result.energy;
        les_.explicit_forces = lr_result.forces;
        les_.charge_adjoints = lr_result.charge_adjoints;
        les_.strain_derivative = lr_result.strain_derivative;
        Kokkos::deep_copy(execution_space, les_.energy_host, les_.energy_device);

        apply_tile_v4_les_barrier_outputs(
            execution_space, num_atoms, volume,
            global_node_energies, les_.atomic_energies,
            global_atom_forces, les_.explicit_forces,
            global_stress, les_.strain_derivative);
    };

    if (single_tile_eligible) {
        // Single-tile MACELES fast path: Pass 1 retains the single tile's live
        // activations & charge readout gradient across the electrostatic
        // barrier, so Pass 2 injects w = dE_LR/dq and runs reverse directly
        // without rematerializing Layer 0 / Layer 1 forward!
        num_tiles_run = 1;
        int n_own = 0;
        int n_act = 0;
        int n_edges_cand = 0;
        const double single_tile_skin = std::min(0.4, 0.1 * this->r_cut);
        if (cache_hit) {
            ++this->tile_v4_topology_cache_hits;
            const auto& c = state.single_tile_cache;
            n_own = c.num_owned;
            n_act = c.num_active;
            n_edges_cand = c.num_total_edges;
            max_owned = static_cast<std::size_t>(c.num_owned);
            max_active = static_cast<std::size_t>(c.num_active);
            max_features = static_cast<std::size_t>(c.num_features);
            max_edges = static_cast<std::size_t>(c.num_total_edges);
            this->refresh_tile_v4_single_tile_geometry(
                positions, 0, tile_xyz, tile_radii, tile_local_to_global);
        } else {
            ++this->tile_v4_topology_cache_misses;
            const std::span<const int> owned_slice(
                state.partition.ordered_atoms.data(), num_atoms);
            auto& tile = state.tile_buf[0];
            state.tile_scratch[0].prepare(num_atoms);
            if (use_device_search) {
                state.device_search.prepare(
                    execution_space, state.cell_list, /*record_shifts=*/true,
                    /*strict_budget=*/false);
                state.device_search.begin_tile(execution_space, /*record_shifts=*/true);
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, 2, state.tile_scratch[0], tile,
                    /*record_shifts=*/true, /*allow_parallel=*/false,
                    &state.device_search);
            } else {
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, 2, state.tile_scratch[0], tile,
                    /*record_shifts=*/true, /*allow_parallel=*/true);
            }
            n_own = tile.num_owned;
            n_act = tile.num_active;
            n_edges_cand = tile.num_total_edges;
            max_owned = static_cast<std::size_t>(tile.num_owned);
            max_active = static_cast<std::size_t>(tile.num_active);
            max_features = static_cast<std::size_t>(tile.num_features);
            max_edges = static_cast<std::size_t>(tile.num_total_edges);

            state.wait_staging_slot(execution_space, 0);
            Kokkos::View<double*> cell_sub;
            upload_pinned_to_subview(
                execution_space, state.global_cell, state.pin_cell[0],
                cell_sub, cell.data(), cell.size(), false,
                "tile_v4 les global cell", "tile_v4 les pin cell");
            this->load_tile_v4_tile_graph(
                tile, 0, /*upload_shifts=*/true, tile_xyz, tile_radii,
                tile_local_to_global,
                use_device_search ? &state.device_search : nullptr);
        }
        (void)n_edges_cand;
        this->foundation_tile_v4_tile_has_skin = true;
        FoundationPipelineCursor<Precision> cursor(
            *this,
            Kokkos::View<const double*>(tile_xyz),
            Kokkos::View<const double*>(tile_radii),
            {});
        this->begin_tile_v4_tile_cursor(cursor, n_act);
        const int active_edges = static_cast<int>(
            this->foundation_pipeline_active_compact_edges);

        this->run_tile_v4_tile_zbl(n_own, active_edges);
        this->run_tile_v4_tile_transitions(
            cursor,
            {"r0_forward", "gemm_r0_forward", "m0_forward", "gemm_h1_forward"},
            false, n_act, active_edges, empty_offsets);
        Kokkos::deep_copy(
            execution_space,
            Kokkos::subview(
                this->foundation_pipeline_m0_scalar_adj,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(n_act) * channels_sz)),
            Precision(0));
        this->run_tile_v4_tile_transitions(
            cursor,
            {"r1_forward", "gemm_a1_forward", "m1_forward", "readout"},
            false, n_own, active_edges, empty_offsets);

        {
            const auto l2g = tile_local_to_global;
            const auto src_e = this->node_energies;
            Kokkos::parallel_for(
                "tile-v4 LES scatter SR energies",
                Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                KOKKOS_LAMBDA(const int row) {
                    global_node_energies(l2g(row)) = src_e(row);
                });
        }
        {
            const auto m0 = this->foundation_pipeline_m0;
            const auto w1 = les_.readout_1_weights;
            const auto q1 = state.tile_les_q1;
            Kokkos::parallel_for(
                "tile-v4 LES tile charge readout 1",
                Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                KOKKOS_LAMBDA(const int row) {
                    const int base = row * channels;
                    double value = 0.0;
                    for (int c = 0; c < channels; ++c)
                        value += w1(c) * static_cast<double>(m0(base + c));
                    q1(row) = value;
                });
        }
        reconstruct_tile_h2(n_own);
        {
            const auto h2_sub = Kokkos::subview(
                les_.staged_h2, Kokkos::make_pair(0, n_own), Kokkos::ALL);
            const auto q2_sub = Kokkos::subview(
                state.tile_les_q2, Kokkos::make_pair(0, n_own));
            const auto g2_sub = Kokkos::subview(
                les_.charge_readout_2_gradient,
                Kokkos::make_pair(0, n_own), Kokkos::ALL);
            les_.readout_2.evaluate_gradient(
                execution_space, h2_sub, q2_sub, g2_sub, false);
        }
        {
            const auto q1 = state.tile_les_q1;
            const auto q2 = state.tile_les_q2;
            const auto global_q1 = les_.charge_readout_1;
            const auto global_q2 = les_.charge_readout_2;
            const auto global_q = les_.latent_charges;
            const auto l2g = tile_local_to_global;
            const double out_scale = les_.parameters->output_scale;
            Kokkos::parallel_for(
                "tile-v4 LES scatter tile charges",
                Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                KOKKOS_LAMBDA(const int row) {
                    const int g = l2g(row);
                    const double v1 = q1(row);
                    const double v2 = q2(row);
                    global_q1(g) = v1;
                    global_q2(g) = v2;
                    global_q(g) = out_scale * (v1 + v2);
                });
        }

        // Global electrostatic barrier.
        run_global_electrostatic_barrier();

        // Inject charge adjoints and run reverse on the live single tile.
        inject_charge_adjoints(n_own);
        Kokkos::deep_copy(
            execution_space,
            Kokkos::subview(
                this->foundation_pipeline_h1_adj,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(n_act) * hidden * channels_sz)),
            Precision(0));
        Kokkos::deep_copy(
            execution_space,
            Kokkos::subview(
                this->foundation_pipeline_density_dot1,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(n_act))),
            Precision(0));
        this->run_tile_v4_tile_transitions(
            cursor,
            {"m1_reverse", "gemm_a1_reverse", "r1_reverse",
             "gemm_h1_reverse", "m0_reverse", "gemm_r0_reverse", "r0_reverse"},
            false, n_act, active_edges, empty_offsets);
        this->fold_tile_v4_tile_outputs(
            n_own, n_act, active_edges, this->A0_scaled, this->A1_scaled,
            volume, tile_local_to_global, global_atom_forces, global_stress);
        peak_workspace = std::max(peak_workspace, measure_tile_workspace());

        // Commit exact Verlet-skin cache metadata only after full execution succeeds.
        if (!cache_hit) {
            const auto& tile = state.tile_buf[0];
            auto& c = state.single_tile_cache;
            c.valid = true;
            c.num_atoms = num_atoms;
            c.num_interactions = 2;
            c.skin = single_tile_skin;
            c.num_owned = tile.num_owned;
            c.num_active = tile.num_active;
            c.num_features = tile.num_features;
            c.num_owned_edges = tile.num_owned_edges;
            c.num_total_edges = tile.num_total_edges;
            std::copy(cell.begin(), cell.end(), c.ref_cell.begin());
            for (int i = 0; i < 3; ++i)
                c.ref_pbc[i] = (pbc[i] != 0) ? 1 : 0;
            c.ref_positions.assign(positions.begin(), positions.end());
            c.ref_types.assign(node_types_in.begin(), node_types_in.end());
            c.row_group_offsets = tile.row_group_offsets;
            c.row_group_types = tile.row_group_types;
            c.tile_node_types = tile.node_types;
            c.tile_first_neigh = tile.first_neigh;
        }
    } else {
        // Multi-tile barrier-partitioned rematerialized streaming with
        // double-buffered producer/consumer overlap on both sweeps.
        ++this->tile_v4_topology_cache_misses;
        this->foundation_tile_v4_tile_has_skin = false;
        const std::size_t n_tiles = state.partition.num_tiles();
        num_tiles_run = n_tiles;
        state.tile_scratch[0].prepare(num_atoms);
        if (!use_device_search && n_tiles > 1)
            state.tile_scratch[1].prepare(num_atoms);
        if (use_device_search) {
            state.device_search.prepare(
                execution_space, state.cell_list, /*record_shifts=*/false,
                /*strict_budget=*/(memory_budget_bytes > 0));
        }

        auto build_tile_into = [&](const std::size_t idx) {
            const std::size_t begin = state.partition.tile_offsets[idx];
            const std::size_t end = state.partition.tile_offsets[idx + 1];
            const std::span<const int> owned_slice(
                state.partition.ordered_atoms.data() + begin, end - begin);
            const std::size_t buf_slot = use_device_search ? 0u : (idx & 1u);
            if (use_device_search) {
                state.device_search.begin_tile(execution_space, /*record_shifts=*/false);
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, 2,
                    state.tile_scratch[0], state.tile_buf[0],
                    /*record_shifts=*/false, /*allow_parallel=*/false,
                    &state.device_search);
            } else {
                symmetrix::spatial_tiles::build_spatial_tile_graph(
                    state.cell_list, owned_slice, 2,
                    state.tile_scratch[buf_slot], state.tile_buf[buf_slot],
                    /*record_shifts=*/false, /*allow_parallel=*/true);
            }
        };

        // Pass 1: Forward sweep -> SR node_energies + q_raw.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (!use_device_search && n_tiles > 0)
            build_tile_into(0);
#endif
        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            ScopedProducerThread next_producer;
            if (!use_device_search && tile_idx + 1 < n_tiles) {
                const std::size_t next_idx = tile_idx + 1;
                next_producer.worker = std::thread([&, next_idx]() {
                    try {
                        build_tile_into(next_idx);
                    } catch (...) {
                        next_producer.error = std::current_exception();
                    }
                });
            }
            if (use_device_search)
                build_tile_into(tile_idx);
#else
            build_tile_into(tile_idx);
#endif

            const std::size_t buf_slot = use_device_search ? 0u : (tile_idx & 1u);
            const auto& tile = state.tile_buf[buf_slot];
            if (tile.num_owned > 0) {
                max_owned = std::max(max_owned, static_cast<std::size_t>(tile.num_owned));
                max_active = std::max(max_active, static_cast<std::size_t>(tile.num_active));
                max_features = std::max(max_features, static_cast<std::size_t>(tile.num_features));
                max_edges = std::max(max_edges, static_cast<std::size_t>(tile.num_total_edges));

                this->load_tile_v4_tile_graph(
                    tile, buf_slot, /*upload_shifts=*/false,
                    tile_xyz, tile_radii, tile_local_to_global,
                    use_device_search ? &state.device_search : nullptr);
                FoundationPipelineCursor<Precision> cursor(
                    *this,
                    Kokkos::View<const double*>(tile_xyz),
                    Kokkos::View<const double*>(tile_radii),
                    {});
                this->begin_tile_v4_tile_cursor(cursor, tile.num_active);

                const int active_edges = static_cast<int>(
                    this->foundation_pipeline_active_compact_edges);
                const int actual_owned_edges = compute_owned_offsets(
                    tile.num_owned, tile.num_active, tile.num_total_edges,
                    tile.num_owned_edges, tile.first_neigh, false);
                const bool split_window = (tile.num_owned < tile.num_active);
                const int n_own = tile.num_owned;

                this->run_tile_v4_tile_zbl(n_own, active_edges);
                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"r0_forward", "gemm_r0_forward", "m0_forward", "gemm_h1_forward"},
                    false, tile.num_active, active_edges, empty_offsets);
                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"r1_forward", "gemm_a1_forward", "m1_forward", "readout"},
                    split_window, n_own, actual_owned_edges, state.owned_offsets_host);

                {
                    const auto l2g = tile_local_to_global;
                    const auto src_e = this->node_energies;
                    Kokkos::parallel_for(
                        "tile-v4 LES scatter SR energies",
                        Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                        KOKKOS_LAMBDA(const int row) {
                            global_node_energies(l2g(row)) = src_e(row);
                        });
                }
                {
                    const auto m0 = this->foundation_pipeline_m0;
                    const auto w1 = les_.readout_1_weights;
                    const auto q1 = state.tile_les_q1;
                    Kokkos::parallel_for(
                        "tile-v4 LES tile charge readout 1",
                        Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                        KOKKOS_LAMBDA(const int row) {
                            const int base = row * channels;
                            double value = 0.0;
                            for (int c = 0; c < channels; ++c)
                                value += w1(c) * static_cast<double>(m0(base + c));
                            q1(row) = value;
                        });
                }
                reconstruct_tile_h2(n_own);
                {
                    const auto h2_sub = Kokkos::subview(
                        les_.staged_h2, Kokkos::make_pair(0, n_own), Kokkos::ALL);
                    const auto q2_sub = Kokkos::subview(
                        state.tile_les_q2, Kokkos::make_pair(0, n_own));
                    const auto g2_sub = Kokkos::subview(
                        les_.charge_readout_2_gradient,
                        Kokkos::make_pair(0, n_own), Kokkos::ALL);
                    les_.readout_2.evaluate_gradient(
                        execution_space, h2_sub, q2_sub, g2_sub, false);
                }
                {
                    const auto q1 = state.tile_les_q1;
                    const auto q2 = state.tile_les_q2;
                    const auto global_q1 = les_.charge_readout_1;
                    const auto global_q2 = les_.charge_readout_2;
                    const auto global_q = les_.latent_charges;
                    const auto l2g = tile_local_to_global;
                    const double out_scale = les_.parameters->output_scale;
                    Kokkos::parallel_for(
                        "tile-v4 LES scatter tile charges",
                        Kokkos::RangePolicy<execution_space_type>(execution_space, 0, n_own),
                        KOKKOS_LAMBDA(const int row) {
                            const int g = l2g(row);
                            const double v1 = q1(row);
                            const double v2 = q2(row);
                            global_q1(g) = v1;
                            global_q2(g) = v2;
                            global_q(g) = out_scale * (v1 + v2);
                        });
                }
                peak_workspace = std::max(peak_workspace, measure_tile_workspace());
            }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            next_producer.join();
#endif
        }

        // Global Electrostatic Barrier.
        run_global_electrostatic_barrier();

        // Pass 2: Rematerialized reverse sweep over spatial tiles.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (!use_device_search && n_tiles > 0)
            build_tile_into(0);
#endif
        for (std::size_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            ScopedProducerThread next_producer;
            if (!use_device_search && tile_idx + 1 < n_tiles) {
                const std::size_t next_idx = tile_idx + 1;
                next_producer.worker = std::thread([&, next_idx]() {
                    try {
                        build_tile_into(next_idx);
                    } catch (...) {
                        next_producer.error = std::current_exception();
                    }
                });
            }
            if (use_device_search)
                build_tile_into(tile_idx);
#else
            build_tile_into(tile_idx);
#endif

            const std::size_t buf_slot = use_device_search ? 0u : (tile_idx & 1u);
            const auto& tile = state.tile_buf[buf_slot];
            if (tile.num_owned > 0) {
                this->load_tile_v4_tile_graph(
                    tile, buf_slot, /*upload_shifts=*/false,
                    tile_xyz, tile_radii, tile_local_to_global,
                    use_device_search ? &state.device_search : nullptr);
                FoundationPipelineCursor<Precision> cursor(
                    *this,
                    Kokkos::View<const double*>(tile_xyz),
                    Kokkos::View<const double*>(tile_radii),
                    {});
                this->begin_tile_v4_tile_cursor(cursor, tile.num_active);

                const int active_edges = static_cast<int>(
                    this->foundation_pipeline_active_compact_edges);
                const int actual_owned_edges = compute_owned_offsets(
                    tile.num_owned, tile.num_active, tile.num_total_edges,
                    tile.num_owned_edges, tile.first_neigh, false);
                const bool split_window = (tile.num_owned < tile.num_active);
                const int n_own = tile.num_owned;

                this->run_tile_v4_tile_zbl(n_own, active_edges);
                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"r0_forward", "gemm_r0_forward", "m0_forward", "gemm_h1_forward"},
                    false, tile.num_active, active_edges, empty_offsets);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        this->foundation_pipeline_m0_scalar_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(tile.num_active) * channels_sz)),
                    Precision(0));

                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"r1_forward", "gemm_a1_forward", "m1_forward", "readout"},
                    split_window, n_own, actual_owned_edges, state.owned_offsets_host);

                reconstruct_tile_h2(n_own);
                {
                    const auto h2_sub = Kokkos::subview(
                        les_.staged_h2, Kokkos::make_pair(0, n_own), Kokkos::ALL);
                    const auto q2_sub = Kokkos::subview(
                        state.tile_les_q2, Kokkos::make_pair(0, n_own));
                    const auto g2_sub = Kokkos::subview(
                        les_.charge_readout_2_gradient,
                        Kokkos::make_pair(0, n_own), Kokkos::ALL);
                    les_.readout_2.evaluate_gradient(
                        execution_space, h2_sub, q2_sub, g2_sub, false);
                }
                inject_charge_adjoints(n_own);

                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        this->foundation_pipeline_h1_adj,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(tile.num_active) * hidden * channels_sz)),
                    Precision(0));
                Kokkos::deep_copy(
                    execution_space,
                    Kokkos::subview(
                        this->foundation_pipeline_density_dot1,
                        Kokkos::make_pair(
                            std::size_t(0),
                            static_cast<std::size_t>(tile.num_active))),
                    Precision(0));

                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"m1_reverse", "gemm_a1_reverse", "r1_reverse"},
                    split_window, n_own, actual_owned_edges, state.owned_offsets_host);
                this->run_tile_v4_tile_transitions(
                    cursor,
                    {"gemm_h1_reverse", "m0_reverse", "gemm_r0_reverse", "r0_reverse"},
                    false, tile.num_active, active_edges, empty_offsets);

                this->fold_tile_v4_tile_outputs(
                    n_own, tile.num_active, active_edges,
                    this->A0_scaled, this->A1_scaled,
                    volume, tile_local_to_global,
                    global_atom_forces, global_stress);

                peak_workspace = std::max(peak_workspace, measure_tile_workspace());
            }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            next_producer.join();
#endif
        }
    }

    // Single-fence pinned D2H readback.
    ensure_pinned_storage(
        state.pin_out_energies, num_atoms, false, "tile_v4 les pin out energies");
    ensure_pinned_storage(
        state.pin_out_forces, 3 * num_atoms, false, "tile_v4 les pin out forces");
    ensure_pinned_storage(
        state.pin_out_stress, 9, false, "tile_v4 les pin out stress");
    auto out_e_host = Kokkos::subview(
        state.pin_out_energies, Kokkos::make_pair(std::size_t(0), num_atoms));
    auto out_f_host = Kokkos::subview(
        state.pin_out_forces, Kokkos::make_pair(std::size_t(0), 3 * num_atoms));
    auto out_s_host = Kokkos::subview(
        state.pin_out_stress, Kokkos::make_pair(std::size_t(0), std::size_t(9)));
    Kokkos::deep_copy(execution_space, out_e_host, global_node_energies);
    Kokkos::deep_copy(execution_space, out_f_host, global_atom_forces);
    Kokkos::deep_copy(execution_space, out_s_host, global_stress);
    execution_space.fence("tile-v4 LES evaluation complete");
    state.clear_pending_events();

    les_.energy = les_.energy_host();
    les_.energy_copy_pending = false;
    les_.geometry_ready = false;
    les_.charge_readouts_ready = false;
    les_.charge_readout_nodes = 0;
    les_.results_ready = true;

    this->node_energies = global_node_energies;
    this->atom_forces = global_atom_forces;
    this->stress_tensor = global_stress;
    guard.committed = true;

    this->tile_v4_last_system_atoms = num_atoms;
    this->tile_v4_last_tile_atoms = resolved_tile_atoms;
    this->tile_v4_last_tile_count = num_tiles_run;
    this->tile_v4_last_max_tile_owned = max_owned;
    this->tile_v4_last_max_tile_active_nodes = max_active;
    this->tile_v4_last_max_tile_feature_nodes = max_features;
    this->tile_v4_last_max_tile_edges = max_edges;
    this->tile_v4_last_workspace_peak_bytes = peak_workspace;
    this->tile_v4_last_persistent_bytes = checked_tile_v4_add(
        checked_tile_v4_add(
            state.cell_list.persistent_bytes(),
            state.tile_scratch[0].bytes()),
        checked_tile_v4_mul(13u * num_atoms + 18u, sizeof(double)));
    this->foundation_pipeline_workspace_bytes = peak_workspace;

    FoundationPipelineReducedResult result;
    result.node_energies.assign(out_e_host.data(), out_e_host.data() + num_atoms);
    result.atom_forces.assign(out_f_host.data(), out_f_host.data() + 3 * num_atoms);
    result.stress.assign(out_s_host.data(), out_s_host.data() + 9);
    return result;
}

template class MACEKokkos<float>;
template class MACEKokkos<double>;

template symmetrix::foundation_pipeline::FoundationPipelineReducedResult
MACELESKokkos<float>::compute_tile_v4_les_evaluation(
    std::span<const double>, std::span<const int>, std::span<const double>,
    std::span<const int>, std::int64_t, double, std::size_t);
template symmetrix::foundation_pipeline::FoundationPipelineReducedResult
MACELESKokkos<double>::compute_tile_v4_les_evaluation(
    std::span<const double>, std::span<const int>, std::span<const double>,
    std::span<const int>, std::int64_t, double, std::size_t);
