#include "foundation_spatial_tiles_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace symmetrix::spatial_tiles {

namespace {

using ExecSpace = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using PinnedSpace = Kokkos::SharedHostPinnedSpace;
#else
using PinnedSpace = Kokkos::HostSpace;
#endif

KOKKOS_INLINE_FUNCTION int device_floor_div(
    const int numerator, const int denominator) noexcept
{
    const int q = numerator / denominator;
    const int r = numerator % denominator;
    return (r != 0 && ((r < 0) != (denominator < 0))) ? (q - 1) : q;
}

inline std::size_t grow_cap(
    const std::size_t current,
    const std::size_t needed,
    const bool strict_budget) noexcept
{
    if (needed <= current)
        return current;
    if (strict_budget)
        return needed;
    const std::size_t headroom = needed + (needed >> 3);
    return std::max(needed, headroom);
}

template <typename T>
void ensure_dev(
    const ExecSpace& exec,
    Kokkos::View<T*>& storage,
    const std::size_t needed,
    const bool strict_budget,
    const char* label)
{
    if (needed == 0 || storage.extent(0) >= needed)
        return;
    if (storage.extent(0) > 0)
        exec.fence("tile-v4 device spatial grow storage");
    const std::size_t cap = grow_cap(storage.extent(0), needed, strict_budget);
    storage = Kokkos::View<T*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cap);
}

template <typename T>
void ensure_pin(
    Kokkos::View<T*, PinnedSpace>& storage,
    const std::size_t needed,
    const bool strict_budget,
    const char* label)
{
    if (needed == 0 || storage.extent(0) >= needed)
        return;
    const std::size_t cap = grow_cap(storage.extent(0), needed, strict_budget);
    storage = Kokkos::View<T*, PinnedSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cap);
}

template <typename T>
void upload_via_pin(
    const ExecSpace& exec,
    Kokkos::View<T*>& dev,
    Kokkos::View<T*, PinnedSpace>& pin,
    const T* src,
    const std::size_t count,
    const bool strict_budget,
    const char* dev_label,
    const char* pin_label)
{
    if (count == 0)
        return;
    ensure_dev(exec, dev, count, strict_budget, dev_label);
    ensure_pin(pin, count, strict_budget, pin_label);
    std::memcpy(pin.data(), src, count * sizeof(T));
    Kokkos::deep_copy(
        exec,
        Kokkos::subview(dev, Kokkos::make_pair(std::size_t(0), count)),
        Kokkos::subview(pin, Kokkos::make_pair(std::size_t(0), count)));
}

// Coalesced bin-order packing of wrapped coordinates and wrap shifts.
void launch_pack_bin_atoms(
    const ExecSpace& exec,
    const int num_atoms,
    const bool record_shifts,
    const Kokkos::View<const int*>& bin_atoms,
    const Kokkos::View<const double*>& wpos,
    const Kokkos::View<const int*>& wshifts,
    const Kokkos::View<double*>& sorted_wpos,
    const Kokkos::View<int*>& sorted_ids,
    const Kokkos::View<int*>& sorted_wshifts)
{
    if (num_atoms <= 0)
        return;
    Kokkos::parallel_for(
        "tile-v4 device pack bin atoms",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, num_atoms),
        KOKKOS_LAMBDA(const int slot) {
            const int atom = bin_atoms(slot);
            sorted_ids(slot) = atom;
            const std::size_t a3 = 3u * static_cast<std::size_t>(atom);
            const std::size_t s3 = 3u * static_cast<std::size_t>(slot);
            sorted_wpos(s3) = wpos(a3);
            sorted_wpos(s3 + 1) = wpos(a3 + 1);
            sorted_wpos(s3 + 2) = wpos(a3 + 2);
            if (record_shifts) {
                sorted_wshifts(s3) = wshifts(a3);
                sorted_wshifts(s3 + 1) = wshifts(a3 + 1);
                sorted_wshifts(s3 + 2) = wshifts(a3 + 2);
            }
        });
}

struct CellGridParams {
    int bins_x;
    int bins_y;
    int bins_z;
    int reach_x;
    int reach_y;
    int reach_z;
    int pbc_x;
    int pbc_y;
    int pbc_z;
    double cutoff;
    double cutoff_sq;
    double basis[9];
};

// Pass 1: count exact neighbors per receiver on device.
void launch_count_shell_degrees(
    const ExecSpace& exec,
    const int num_receivers,
    const CellGridParams grid,
    const Kokkos::View<const int*>& receivers,
    const Kokkos::View<const int*>& atom_bins,
    const Kokkos::View<const double*>& wpos,
    const Kokkos::View<const int*>& bin_offsets,
    const Kokkos::View<const double*>& sorted_wpos,
    const Kokkos::View<const int*>& sorted_ids,
    const Kokkos::View<int*>& degrees)
{
    if (num_receivers <= 0)
        return;
    Kokkos::parallel_for(
        "tile-v4 device shell degree count",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, num_receivers),
        KOKKOS_LAMBDA(const int r) {
            const int receiver = receivers(r);
            const int rec_bin = atom_bins(receiver);
            const int rec_x = rec_bin % grid.bins_x;
            const int rec_y = (rec_bin / grid.bins_x) % grid.bins_y;
            const int rec_z = rec_bin / (grid.bins_x * grid.bins_y);
            const std::size_t r3 = 3u * static_cast<std::size_t>(receiver);
            const double rx = wpos(r3);
            const double ry = wpos(r3 + 1);
            const double rz = wpos(r3 + 2);
            int count = 0;

            for (int dz = -grid.reach_z; dz <= grid.reach_z; ++dz) {
                const int raw_z = rec_z + dz;
                int image_z = 0;
                int src_z = raw_z;
                if (grid.pbc_z) {
                    image_z = device_floor_div(raw_z, grid.bins_z);
                    src_z = raw_z - image_z * grid.bins_z;
                } else if (raw_z < 0 || raw_z >= grid.bins_z) {
                    continue;
                }
                const double sz_x = static_cast<double>(image_z) * grid.basis[6];
                const double sz_y = static_cast<double>(image_z) * grid.basis[7];
                const double sz_z = static_cast<double>(image_z) * grid.basis[8];
                for (int dy = -grid.reach_y; dy <= grid.reach_y; ++dy) {
                    const int raw_y = rec_y + dy;
                    int image_y = 0;
                    int src_y = raw_y;
                    if (grid.pbc_y) {
                        image_y = device_floor_div(raw_y, grid.bins_y);
                        src_y = raw_y - image_y * grid.bins_y;
                    } else if (raw_y < 0 || raw_y >= grid.bins_y) {
                        continue;
                    }
                    const double syz_x = sz_x + static_cast<double>(image_y) * grid.basis[3];
                    const double syz_y = sz_y + static_cast<double>(image_y) * grid.basis[4];
                    const double syz_z = sz_z + static_cast<double>(image_y) * grid.basis[5];
                    const std::size_t zy_base =
                        (static_cast<std::size_t>(src_z) * static_cast<std::size_t>(grid.bins_y)
                            + static_cast<std::size_t>(src_y))
                        * static_cast<std::size_t>(grid.bins_x);
                    for (int dx = -grid.reach_x; dx <= grid.reach_x; ++dx) {
                        const int raw_x = rec_x + dx;
                        int image_x = 0;
                        int src_x = raw_x;
                        if (grid.pbc_x) {
                            image_x = device_floor_div(raw_x, grid.bins_x);
                            src_x = raw_x - image_x * grid.bins_x;
                        } else if (raw_x < 0 || raw_x >= grid.bins_x) {
                            continue;
                        }
                        const double shift_x = syz_x + static_cast<double>(image_x) * grid.basis[0];
                        const double shift_y = syz_y + static_cast<double>(image_x) * grid.basis[1];
                        const double shift_z = syz_z + static_cast<double>(image_x) * grid.basis[2];
                        const std::size_t src_bin = zy_base + static_cast<std::size_t>(src_x);
                        const int begin = bin_offsets(src_bin);
                        const int end = bin_offsets(src_bin + 1);
                        const bool zero_image = (image_x == 0 && image_y == 0 && image_z == 0);
                        for (int slot = begin; slot < end; ++slot) {
                            const int source = sorted_ids(slot);
                            if (source == receiver && zero_image)
                                continue;
                            const std::size_t s3 = 3u * static_cast<std::size_t>(slot);
                            const double vx = sorted_wpos(s3) - rx + shift_x;
                            const double vy = sorted_wpos(s3 + 1) - ry + shift_y;
                            const double vz = sorted_wpos(s3 + 2) - rz + shift_z;
                            const double d2 = vx * vx + vy * vy + vz * vz;
                            if (!(d2 > 0.0) || d2 >= grid.cutoff_sq)
                                continue;
                            if (Kokkos::sqrt(d2) < grid.cutoff)
                                ++count;
                        }
                    }
                }
            }
            degrees(r) = count;
        });
}

// Pass 2: exclusive prefix scan over shell receiver degrees.
std::size_t launch_scan_shell_offsets(
    const ExecSpace& exec,
    const int num_receivers,
    const Kokkos::View<const int*>& degrees,
    const Kokkos::View<std::size_t*>& offsets)
{
    if (num_receivers <= 0)
        return 0;
    std::size_t total = 0;
    Kokkos::parallel_scan(
        "tile-v4 device shell offset scan",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, num_receivers),
        KOKKOS_LAMBDA(const int r, std::size_t& running, const bool final_pass) {
            const std::size_t d = static_cast<std::size_t>(degrees(r));
            if (final_pass)
                offsets(r) = running;
            running += d;
        },
        total);
    return total;
}

// Pass 3: emit exact ordered edges on device and record deduplicated global
// source atom IDs via monotonic device stamps.
void launch_emit_shell_edges(
    const ExecSpace& exec,
    const int num_receivers,
    const std::size_t edge_base,
    const int receiver_local_base,
    const bool record_shifts,
    const std::uint32_t stamp,
    const CellGridParams grid,
    const Kokkos::View<const int*>& receivers,
    const Kokkos::View<const std::size_t*>& offsets,
    const Kokkos::View<const int*>& atom_bins,
    const Kokkos::View<const double*>& wpos,
    const Kokkos::View<const int*>& wshifts,
    const Kokkos::View<const int*>& bin_offsets,
    const Kokkos::View<const double*>& sorted_wpos,
    const Kokkos::View<const int*>& sorted_ids,
    const Kokkos::View<const int*>& sorted_wshifts,
    const Kokkos::View<int*>& out_global_sources,
    const Kokkos::View<double*>& out_xyz,
    const Kokkos::View<double*>& out_radii,
    const Kokkos::View<int*>& out_shifts,
    const Kokkos::View<int*>& out_receivers,
    const Kokkos::View<std::uint32_t*>& atom_stamp,
    const Kokkos::View<int*>& unique_count,
    const Kokkos::View<int*>& unique_sources)
{
    if (num_receivers <= 0)
        return;
    Kokkos::parallel_for(
        "tile-v4 device shell edge emit",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, num_receivers),
        KOKKOS_LAMBDA(const int r) {
            const int receiver = receivers(r);
            const int local_rec = receiver_local_base + r;
            const int rec_bin = atom_bins(receiver);
            const int rec_x = rec_bin % grid.bins_x;
            const int rec_y = (rec_bin / grid.bins_x) % grid.bins_y;
            const int rec_z = rec_bin / (grid.bins_x * grid.bins_y);
            const std::size_t r3 = 3u * static_cast<std::size_t>(receiver);
            const double rx = wpos(r3);
            const double ry = wpos(r3 + 1);
            const double rz = wpos(r3 + 2);
            const int rec_kx = record_shifts ? wshifts(r3) : 0;
            const int rec_ky = record_shifts ? wshifts(r3 + 1) : 0;
            const int rec_kz = record_shifts ? wshifts(r3 + 2) : 0;
            std::size_t dst = edge_base + offsets(r);

            for (int dz = -grid.reach_z; dz <= grid.reach_z; ++dz) {
                const int raw_z = rec_z + dz;
                int image_z = 0;
                int src_z = raw_z;
                if (grid.pbc_z) {
                    image_z = device_floor_div(raw_z, grid.bins_z);
                    src_z = raw_z - image_z * grid.bins_z;
                } else if (raw_z < 0 || raw_z >= grid.bins_z) {
                    continue;
                }
                const double sz_x = static_cast<double>(image_z) * grid.basis[6];
                const double sz_y = static_cast<double>(image_z) * grid.basis[7];
                const double sz_z = static_cast<double>(image_z) * grid.basis[8];
                for (int dy = -grid.reach_y; dy <= grid.reach_y; ++dy) {
                    const int raw_y = rec_y + dy;
                    int image_y = 0;
                    int src_y = raw_y;
                    if (grid.pbc_y) {
                        image_y = device_floor_div(raw_y, grid.bins_y);
                        src_y = raw_y - image_y * grid.bins_y;
                    } else if (raw_y < 0 || raw_y >= grid.bins_y) {
                        continue;
                    }
                    const double syz_x = sz_x + static_cast<double>(image_y) * grid.basis[3];
                    const double syz_y = sz_y + static_cast<double>(image_y) * grid.basis[4];
                    const double syz_z = sz_z + static_cast<double>(image_y) * grid.basis[5];
                    const std::size_t zy_base =
                        (static_cast<std::size_t>(src_z) * static_cast<std::size_t>(grid.bins_y)
                            + static_cast<std::size_t>(src_y))
                        * static_cast<std::size_t>(grid.bins_x);
                    for (int dx = -grid.reach_x; dx <= grid.reach_x; ++dx) {
                        const int raw_x = rec_x + dx;
                        int image_x = 0;
                        int src_x = raw_x;
                        if (grid.pbc_x) {
                            image_x = device_floor_div(raw_x, grid.bins_x);
                            src_x = raw_x - image_x * grid.bins_x;
                        } else if (raw_x < 0 || raw_x >= grid.bins_x) {
                            continue;
                        }
                        const double shift_x = syz_x + static_cast<double>(image_x) * grid.basis[0];
                        const double shift_y = syz_y + static_cast<double>(image_x) * grid.basis[1];
                        const double shift_z = syz_z + static_cast<double>(image_x) * grid.basis[2];
                        const std::size_t src_bin = zy_base + static_cast<std::size_t>(src_x);
                        const int begin = bin_offsets(src_bin);
                        const int end = bin_offsets(src_bin + 1);
                        const bool zero_image = (image_x == 0 && image_y == 0 && image_z == 0);
                        for (int slot = begin; slot < end; ++slot) {
                            const int source = sorted_ids(slot);
                            if (source == receiver && zero_image)
                                continue;
                            const std::size_t s3 = 3u * static_cast<std::size_t>(slot);
                            const double vx = sorted_wpos(s3) - rx + shift_x;
                            const double vy = sorted_wpos(s3 + 1) - ry + shift_y;
                            const double vz = sorted_wpos(s3 + 2) - rz + shift_z;
                            const double d2 = vx * vx + vy * vy + vz * vz;
                            if (!(d2 > 0.0) || d2 >= grid.cutoff_sq)
                                continue;
                            const double dist = Kokkos::sqrt(d2);
                            if (!(dist < grid.cutoff))
                                continue;
                            out_global_sources(dst) = source;
                            out_xyz(3 * dst) = vx;
                            out_xyz(3 * dst + 1) = vy;
                            out_xyz(3 * dst + 2) = vz;
                            out_radii(dst) = dist;
                            if (record_shifts) {
                                out_shifts(3 * dst) = image_x - sorted_wshifts(s3) + rec_kx;
                                out_shifts(3 * dst + 1) = image_y - sorted_wshifts(s3 + 1) + rec_ky;
                                out_shifts(3 * dst + 2) = image_z - sorted_wshifts(s3 + 2) + rec_kz;
                                out_receivers(dst) = local_rec;
                            }
                            if (Kokkos::atomic_exchange(&atom_stamp(source), stamp) != stamp) {
                                const int pos = Kokkos::atomic_fetch_add(&unique_count(0), 1);
                                unique_sources(pos) = source;
                            }
                            ++dst;
                        }
                    }
                }
            }
        });
}

// Remap device global source IDs to local IDs & species on device.
void launch_materialize_local_edges(
    const ExecSpace& exec,
    const int num_features,
    const int num_edges,
    const Kokkos::View<const int*>& local_to_global,
    const Kokkos::View<int*>& global_to_local,
    const Kokkos::View<const int*>& atom_types,
    const Kokkos::View<const int*>& edge_global_sources,
    const Kokkos::View<int*>& out_neigh_indices,
    const Kokkos::View<int*>& out_neigh_types)
{
    if (num_features > 0) {
        Kokkos::parallel_for(
            "tile-v4 device scatter global_to_local",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, num_features),
            KOKKOS_LAMBDA(const int local) {
                global_to_local(local_to_global(local)) = local;
            });
    }
    if (num_edges > 0) {
        Kokkos::parallel_for(
            "tile-v4 device remap edge sources",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, num_edges),
            KOKKOS_LAMBDA(const int e) {
                const int g_src = edge_global_sources(e);
                out_neigh_indices(e) = global_to_local(g_src);
                out_neigh_types(e) = atom_types(g_src);
            });
    }
}

} // namespace

SpatialSearchMode resolve_spatial_search_mode()
{
    const char* raw = std::getenv("SYMMETRIX_TILE_V4_SPATIAL_SEARCH");
    const std::string_view value = (raw != nullptr) ? std::string_view(raw) : std::string_view();
    if (value.empty() || value == "auto") {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        return SpatialSearchMode::device;
#else
        return SpatialSearchMode::host;
#endif
    }
    if (value == "host")
        return SpatialSearchMode::host;
    if (value == "device") {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        return SpatialSearchMode::device;
#else
        throw std::invalid_argument(
            "SYMMETRIX_TILE_V4_SPATIAL_SEARCH=device requires a CUDA or HIP build.");
#endif
    }
    throw std::invalid_argument(
        "SYMMETRIX_TILE_V4_SPATIAL_SEARCH must be 'auto', 'device', or 'host'.");
}

const char* spatial_search_mode_name(const SpatialSearchMode mode) noexcept
{
    return (mode == SpatialSearchMode::device) ? "device" : "host";
}

struct KokkosSpatialTileSearch::Impl {
    ExecSpace exec{};
    int num_atoms = 0;
    bool strict_budget = false;
    bool record_shifts = false;
    std::size_t tile_edge_cursor = 0;
    int tile_receiver_cursor = 0;
    std::uint32_t current_stamp = 0;

    // Cell-list device storage (high-water).
    Kokkos::View<double*> d_wpos;
    Kokkos::View<int*> d_wshifts;
    Kokkos::View<int*> d_atom_bins;
    Kokkos::View<int*> d_atom_types;
    Kokkos::View<int*> d_bin_offsets;
    Kokkos::View<int*> d_bin_atoms;
    Kokkos::View<double*> d_sorted_wpos;
    Kokkos::View<int*> d_sorted_ids;
    Kokkos::View<int*> d_sorted_wshifts;

    // Per-shell scratch on device.
    Kokkos::View<int*> d_receivers;
    Kokkos::View<int*> d_degrees;
    Kokkos::View<std::size_t*> d_offsets;
    Kokkos::View<std::uint32_t*> d_atom_stamp;
    Kokkos::View<int*> d_unique_count;
    Kokkos::View<int*> d_unique_sources;
    Kokkos::View<int*> d_global_to_local;

    // Per-tile accumulated device edges (high-water).
    Kokkos::View<int*> d_edge_global_sources;
    Kokkos::View<double*> d_edge_xyz;
    Kokkos::View<double*> d_edge_radii;
    Kokkos::View<int*> d_edge_shifts;
    Kokkos::View<int*> d_edge_receivers;

    // Pinned host staging views.
    Kokkos::View<double*, PinnedSpace> pin_wpos;
    Kokkos::View<int*, PinnedSpace> pin_wshifts;
    Kokkos::View<int*, PinnedSpace> pin_atom_bins;
    Kokkos::View<int*, PinnedSpace> pin_atom_types;
    Kokkos::View<int*, PinnedSpace> pin_bin_offsets;
    Kokkos::View<int*, PinnedSpace> pin_bin_atoms;
    Kokkos::View<int*, PinnedSpace> pin_receivers;
    Kokkos::View<int*, PinnedSpace> pin_degrees;
    Kokkos::View<int*, PinnedSpace> pin_unique_count;
    Kokkos::View<int*, PinnedSpace> pin_unique_sources;

    std::uint32_t next_stamp()
    {
        ++current_stamp;
        if (current_stamp == 0) {
            if (num_atoms > 0) {
                Kokkos::deep_copy(
                    exec,
                    Kokkos::subview(
                        d_atom_stamp,
                        Kokkos::make_pair(std::size_t(0), static_cast<std::size_t>(num_atoms))),
                    std::uint32_t(0));
            }
            current_stamp = 1;
        }
        return current_stamp;
    }

    template <typename T>
    void grow_edge_buffer(
        Kokkos::View<T*>& buf,
        const std::size_t existing_count,
        const std::size_t needed_count,
        const char* label)
    {
        if (needed_count <= buf.extent(0))
            return;
        const std::size_t cap = grow_cap(buf.extent(0), needed_count, strict_budget);
        Kokkos::View<T*> next(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cap);
        if (existing_count > 0 && buf.extent(0) >= existing_count) {
            Kokkos::deep_copy(
                exec,
                Kokkos::subview(next, Kokkos::make_pair(std::size_t(0), existing_count)),
                Kokkos::subview(buf, Kokkos::make_pair(std::size_t(0), existing_count)));
        }
        buf = std::move(next);
    }
};

KokkosSpatialTileSearch::KokkosSpatialTileSearch()
    : impl_(std::make_unique<Impl>())
{
}

KokkosSpatialTileSearch::~KokkosSpatialTileSearch() = default;

void KokkosSpatialTileSearch::prepare(
    const ExecutionSpace& exec,
    const SpatialCellList& cell_list,
    const bool record_shifts,
    const bool strict_budget)
{
    auto& st = *impl_;
    st.exec = exec;
    st.num_atoms = cell_list.num_atoms;
    st.strict_budget = strict_budget;
    st.record_shifts = record_shifts;
    st.tile_edge_cursor = 0;
    st.tile_receiver_cursor = 0;

    const std::size_t n = static_cast<std::size_t>(std::max(cell_list.num_atoms, 0));
    const std::size_t num_bins_plus_1 = cell_list.bin_offsets.size();
    if (n == 0)
        return;

    upload_via_pin(
        exec, st.d_wpos, st.pin_wpos, cell_list.wrapped_positions.data(), 3u * n,
        strict_budget, "tile-v4 dev wpos", "tile-v4 pin wpos");
    if (record_shifts) {
        upload_via_pin(
            exec, st.d_wshifts, st.pin_wshifts, cell_list.wrap_shifts.data(), 3u * n,
            strict_budget, "tile-v4 dev wshifts", "tile-v4 pin wshifts");
    }
    upload_via_pin(
        exec, st.d_atom_bins, st.pin_atom_bins, cell_list.atom_bins.data(), n,
        strict_budget, "tile-v4 dev atom_bins", "tile-v4 pin atom_bins");
    upload_via_pin(
        exec, st.d_atom_types, st.pin_atom_types, cell_list.atom_types.data(), n,
        strict_budget, "tile-v4 dev atom_types", "tile-v4 pin atom_types");
    upload_via_pin(
        exec, st.d_bin_offsets, st.pin_bin_offsets, cell_list.bin_offsets.data(),
        num_bins_plus_1, strict_budget, "tile-v4 dev bin_offsets", "tile-v4 pin bin_offsets");
    upload_via_pin(
        exec, st.d_bin_atoms, st.pin_bin_atoms, cell_list.bin_atoms.data(), n,
        strict_budget, "tile-v4 dev bin_atoms", "tile-v4 pin bin_atoms");

    ensure_dev(exec, st.d_sorted_wpos, 3u * n, strict_budget, "tile-v4 dev sorted_wpos");
    ensure_dev(exec, st.d_sorted_ids, n, strict_budget, "tile-v4 dev sorted_ids");
    if (record_shifts)
        ensure_dev(exec, st.d_sorted_wshifts, 3u * n, strict_budget, "tile-v4 dev sorted_wshifts");
    ensure_dev(exec, st.d_global_to_local, n, strict_budget, "tile-v4 dev global_to_local");
    ensure_dev(exec, st.d_unique_sources, n, strict_budget, "tile-v4 dev unique_sources");
    ensure_pin(st.pin_unique_sources, n, strict_budget, "tile-v4 pin unique_sources");
    if (st.d_unique_count.extent(0) < 1) {
        st.d_unique_count = Kokkos::View<int*>(
            Kokkos::view_alloc(
                Kokkos::WithoutInitializing, std::string("tile-v4 dev unique_count")),
            1);
    }
    if (st.pin_unique_count.extent(0) < 1) {
        st.pin_unique_count = Kokkos::View<int*, PinnedSpace>(
            Kokkos::view_alloc(
                Kokkos::WithoutInitializing, std::string("tile-v4 pin unique_count")),
            1);
    }
    if (st.d_atom_stamp.extent(0) < n) {
        const std::size_t cap = grow_cap(st.d_atom_stamp.extent(0), n, strict_budget);
        st.d_atom_stamp = Kokkos::View<std::uint32_t*>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("tile-v4 dev atom_stamp")),
            cap);
        Kokkos::deep_copy(exec, st.d_atom_stamp, std::uint32_t(0));
        st.current_stamp = 0;
    }

    launch_pack_bin_atoms(
        exec, cell_list.num_atoms, record_shifts,
        st.d_bin_atoms, st.d_wpos, st.d_wshifts,
        st.d_sorted_wpos, st.d_sorted_ids, st.d_sorted_wshifts);
}

void KokkosSpatialTileSearch::begin_tile(
    const ExecutionSpace& exec,
    const bool record_shifts)
{
    auto& st = *impl_;
    st.exec = exec;
    st.record_shifts = record_shifts;
    st.tile_edge_cursor = 0;
    st.tile_receiver_cursor = 0;
}

void KokkosSpatialTileSearch::append_shell(
    const SpatialCellList& cells,
    const std::span<const int> receivers,
    std::vector<int>& degrees,
    SpatialTileGraph& out)
{
    auto& st = *impl_;
    const std::size_t n_rec = receivers.size();
    degrees.assign(n_rec, 0);
    if (n_rec == 0)
        return;

    auto& exec = st.exec;
    upload_via_pin(
        exec, st.d_receivers, st.pin_receivers, receivers.data(), n_rec,
        st.strict_budget, "tile-v4 dev receivers", "tile-v4 pin receivers");
    ensure_dev(exec, st.d_degrees, n_rec, st.strict_budget, "tile-v4 dev degrees");
    ensure_dev(exec, st.d_offsets, n_rec, st.strict_budget, "tile-v4 dev offsets");
    ensure_pin(st.pin_degrees, n_rec, st.strict_budget, "tile-v4 pin degrees");

    CellGridParams grid{};
    grid.bins_x = cells.bins[0];
    grid.bins_y = cells.bins[1];
    grid.bins_z = cells.bins[2];
    grid.reach_x = cells.stencil_reach[0];
    grid.reach_y = cells.stencil_reach[1];
    grid.reach_z = cells.stencil_reach[2];
    grid.pbc_x = cells.pbc[0] ? 1 : 0;
    grid.pbc_y = cells.pbc[1] ? 1 : 0;
    grid.pbc_z = cells.pbc[2] ? 1 : 0;
    grid.cutoff = cells.cutoff;
    grid.cutoff_sq = cells.cutoff * cells.cutoff;
    for (int i = 0; i < 9; ++i)
        grid.basis[i] = cells.basis[static_cast<std::size_t>(i)];

    launch_count_shell_degrees(
        exec, static_cast<int>(n_rec), grid,
        st.d_receivers, st.d_atom_bins, st.d_wpos,
        st.d_bin_offsets, st.d_sorted_wpos, st.d_sorted_ids, st.d_degrees);

    const std::size_t shell_edges = launch_scan_shell_offsets(
        exec, static_cast<int>(n_rec), st.d_degrees, st.d_offsets);

    // Copy per-receiver degrees to pinned host staging asynchronously.
    Kokkos::deep_copy(
        exec,
        Kokkos::subview(st.pin_degrees, Kokkos::make_pair(std::size_t(0), n_rec)),
        Kokkos::subview(st.d_degrees, Kokkos::make_pair(std::size_t(0), n_rec)));

    const std::size_t edge_base = st.tile_edge_cursor;
    const std::size_t total_edges = edge_base + shell_edges;
    if (total_edges > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("tile-v4 device tile edge count exceeds 32-bit CSR indexing.");

    if (shell_edges > 0) {
        st.grow_edge_buffer(
            st.d_edge_global_sources, edge_base, total_edges,
            "tile-v4 dev edge_global_sources");
        st.grow_edge_buffer(
            st.d_edge_xyz, 3u * edge_base, 3u * total_edges,
            "tile-v4 dev edge_xyz");
        st.grow_edge_buffer(
            st.d_edge_radii, edge_base, total_edges,
            "tile-v4 dev edge_radii");
        if (st.record_shifts) {
            st.grow_edge_buffer(
                st.d_edge_shifts, 3u * edge_base, 3u * total_edges,
                "tile-v4 dev edge_shifts");
            st.grow_edge_buffer(
                st.d_edge_receivers, edge_base, total_edges,
                "tile-v4 dev edge_receivers");
        }

        const std::uint32_t stamp = st.next_stamp();
        Kokkos::deep_copy(exec, st.d_unique_count, 0);
        launch_emit_shell_edges(
            exec, static_cast<int>(n_rec), edge_base, st.tile_receiver_cursor,
            st.record_shifts, stamp, grid,
            st.d_receivers, st.d_offsets, st.d_atom_bins, st.d_wpos, st.d_wshifts,
            st.d_bin_offsets, st.d_sorted_wpos, st.d_sorted_ids, st.d_sorted_wshifts,
            st.d_edge_global_sources, st.d_edge_xyz, st.d_edge_radii,
            st.d_edge_shifts, st.d_edge_receivers,
            st.d_atom_stamp, st.d_unique_count, st.d_unique_sources);

        Kokkos::deep_copy(exec, st.pin_unique_count, st.d_unique_count);
        exec.fence("tile-v4 device shell unique count");
        const std::size_t n_unique = static_cast<std::size_t>(st.pin_unique_count(0));
        if (n_unique > 0) {
            Kokkos::deep_copy(
                exec,
                Kokkos::subview(st.pin_unique_sources, Kokkos::make_pair(std::size_t(0), n_unique)),
                Kokkos::subview(st.d_unique_sources, Kokkos::make_pair(std::size_t(0), n_unique)));
            exec.fence("tile-v4 device shell unique sources");
            const std::size_t old_sz = out.neigh_indices.size();
            out.neigh_indices.resize(old_sz + n_unique);
            std::memcpy(
                out.neigh_indices.data() + old_sz,
                st.pin_unique_sources.data(),
                n_unique * sizeof(int));
        }
    } else {
        exec.fence("tile-v4 device empty shell degrees");
    }

    std::memcpy(degrees.data(), st.pin_degrees.data(), n_rec * sizeof(int));
    st.tile_edge_cursor = total_edges;
    st.tile_receiver_cursor += static_cast<int>(n_rec);
}

void KokkosSpatialTileSearch::materialize_tile_edges(
    const ExecutionSpace& exec,
    const Kokkos::View<const int*>& local_to_global,
    const std::size_t num_edges,
    const bool strict_budget,
    Kokkos::View<int*>& storage_neigh_indices,
    Kokkos::View<int*>& storage_neigh_types,
    Kokkos::View<int*>& out_neigh_indices,
    Kokkos::View<int*>& out_neigh_types,
    Kokkos::View<double*>& out_xyz,
    Kokkos::View<double*>& out_radii)
{
    auto& st = *impl_;
    if (num_edges == 0) {
        out_neigh_indices = Kokkos::View<int*>();
        out_neigh_types = Kokkos::View<int*>();
        out_xyz = Kokkos::View<double*>();
        out_radii = Kokkos::View<double*>();
        return;
    }
    if (num_edges > st.tile_edge_cursor)
        throw std::logic_error(
            "KokkosSpatialTileSearch::materialize_tile_edges edge count mismatch.");
    ensure_dev(exec, storage_neigh_indices, num_edges, strict_budget, "tile-v4 dev neigh_indices");
    ensure_dev(exec, storage_neigh_types, num_edges, strict_budget, "tile-v4 dev neigh_types");
    out_neigh_indices = Kokkos::subview(
        storage_neigh_indices, Kokkos::make_pair(std::size_t(0), num_edges));
    out_neigh_types = Kokkos::subview(
        storage_neigh_types, Kokkos::make_pair(std::size_t(0), num_edges));
    out_xyz = Kokkos::subview(
        st.d_edge_xyz, Kokkos::make_pair(std::size_t(0), 3u * num_edges));
    out_radii = Kokkos::subview(
        st.d_edge_radii, Kokkos::make_pair(std::size_t(0), num_edges));

    launch_materialize_local_edges(
        exec,
        static_cast<int>(local_to_global.extent(0)),
        static_cast<int>(num_edges),
        local_to_global,
        st.d_global_to_local,
        st.d_atom_types,
        st.d_edge_global_sources,
        out_neigh_indices,
        out_neigh_types);
}

Kokkos::View<const int*> KokkosSpatialTileSearch::edge_shifts_view(
    const std::size_t num_edges) const
{
    const auto& st = *impl_;
    if (num_edges == 0)
        return {};
    return Kokkos::subview(
        st.d_edge_shifts, Kokkos::make_pair(std::size_t(0), 3u * num_edges));
}

Kokkos::View<const int*> KokkosSpatialTileSearch::edge_receivers_view(
    const std::size_t num_edges) const
{
    const auto& st = *impl_;
    if (num_edges == 0)
        return {};
    return Kokkos::subview(
        st.d_edge_receivers, Kokkos::make_pair(std::size_t(0), num_edges));
}

std::size_t KokkosSpatialTileSearch::device_bytes() const noexcept
{
    const auto& st = *impl_;
    return st.d_wpos.extent(0) * sizeof(double)
        + st.d_wshifts.extent(0) * sizeof(int)
        + st.d_atom_bins.extent(0) * sizeof(int)
        + st.d_atom_types.extent(0) * sizeof(int)
        + st.d_bin_offsets.extent(0) * sizeof(int)
        + st.d_bin_atoms.extent(0) * sizeof(int)
        + st.d_sorted_wpos.extent(0) * sizeof(double)
        + st.d_sorted_ids.extent(0) * sizeof(int)
        + st.d_sorted_wshifts.extent(0) * sizeof(int)
        + st.d_receivers.extent(0) * sizeof(int)
        + st.d_degrees.extent(0) * sizeof(int)
        + st.d_offsets.extent(0) * sizeof(std::size_t)
        + st.d_atom_stamp.extent(0) * sizeof(std::uint32_t)
        + st.d_unique_count.extent(0) * sizeof(int)
        + st.d_unique_sources.extent(0) * sizeof(int)
        + st.d_global_to_local.extent(0) * sizeof(int)
        + st.d_edge_global_sources.extent(0) * sizeof(int)
        + st.d_edge_xyz.extent(0) * sizeof(double)
        + st.d_edge_radii.extent(0) * sizeof(double)
        + st.d_edge_shifts.extent(0) * sizeof(int)
        + st.d_edge_receivers.extent(0) * sizeof(int);
}

void KokkosSpatialTileSearch::release()
{
    impl_ = std::make_unique<Impl>();
}

} // namespace symmetrix::spatial_tiles
