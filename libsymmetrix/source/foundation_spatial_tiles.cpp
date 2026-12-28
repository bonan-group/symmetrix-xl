#include "foundation_spatial_tiles.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace symmetrix::spatial_tiles {
namespace {

constexpr std::uint32_t kMortonBitsPerAxis = 21;
constexpr std::uint32_t kMortonMaxCoord = (1u << kMortonBitsPerAxis) - 1u;

std::size_t parse_env_positive_int(const char* name) noexcept
{
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0')
        return 0;
    char* end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (end == raw || val <= 0)
        return 0;
    return static_cast<std::size_t>(val);
}

std::size_t available_affinity_cpus() noexcept
{
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int count = CPU_COUNT(&mask);
        if (count > 0)
            return static_cast<std::size_t>(count);
    }
    // Fallback for hosts with more than CPU_SETSIZE (1024) logical CPUs.
    for (int ncpus = 2048; ncpus <= 65536; ncpus *= 2) {
        cpu_set_t* dyn = CPU_ALLOC(ncpus);
        if (dyn == nullptr)
            break;
        const std::size_t bytes = CPU_ALLOC_SIZE(ncpus);
        CPU_ZERO_S(bytes, dyn);
        const int rc = sched_getaffinity(0, bytes, dyn);
        const int count = (rc == 0) ? CPU_COUNT_S(bytes, dyn) : 0;
        CPU_FREE(dyn);
        if (rc == 0) {
            if (count > 0)
                return static_cast<std::size_t>(count);
            break;
        }
    }
#endif
    return 0;
}

std::size_t compute_worker_count() noexcept
{
    const std::size_t hw = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::thread::hardware_concurrency()));
    std::size_t limit = std::min<std::size_t>(hw, 8u);
    if (const std::size_t affinity = available_affinity_cpus(); affinity > 0)
        limit = std::min(limit, affinity);
    if (const std::size_t omp = parse_env_positive_int("OMP_NUM_THREADS");
        omp > 0)
        limit = std::min(limit, omp);
    if (const std::size_t kokkos = parse_env_positive_int("KOKKOS_NUM_THREADS");
        kokkos > 0)
        limit = std::min(limit, kokkos);
    return std::max<std::size_t>(1, limit);
}

// Lightweight persistent host worker pool using std::thread so CPU, HIP, and
// CUDA builds all parallelize spatial cell-list & halo construction without
// touching OpenMP runtimes.
class SpatialTileHostPool {
public:
    explicit SpatialTileHostPool(const std::size_t total_threads)
        : total_threads_(std::max<std::size_t>(1, total_threads))
    {
        if (total_threads_ <= 1)
            return;
        workers_.reserve(total_threads_ - 1);
        for (std::size_t id = 1; id < total_threads_; ++id) {
            workers_.emplace_back([this, id] { worker_loop(id); });
        }
    }

    ~SpatialTileHostPool()
    {
        if (workers_.empty())
            return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable())
                t.join();
        }
    }

    std::size_t num_threads() const noexcept { return total_threads_; }

    // Execute `fn(thread_id, active_threads)` across `min(requested, total_threads_)`
    // threads (calling thread runs thread_id == 0). Not re-entrant: nested
    // callers fall back cleanly to serial execution on the calling thread.
    template <typename Fn>
    void parallel_run(const std::size_t requested, Fn&& fn)
    {
        const std::size_t count = std::min(requested, total_threads_);
        if (count <= 1) {
            fn(0, 1);
            return;
        }
        std::unique_lock<std::mutex> run_lock(run_mutex_, std::try_to_lock);
        if (!run_lock.owns_lock()) {
            fn(0, 1);
            return;
        }
        std::function<void(std::size_t, std::size_t)> task(
            [&fn](const std::size_t tid, const std::size_t n) { fn(tid, n); });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_task_ = &task;
            active_threads_ = count;
            remaining_workers_ = count - 1;
            worker_error_ = nullptr;
            ++generation_;
        }
        cv_work_.notify_all();
        // Calling thread executes partition 0; always wait for all workers to
        // finish before `task` leaves scope, even if an exception is thrown.
        std::exception_ptr main_error;
        try {
            task(0, count);
        } catch (...) {
            main_error = std::current_exception();
        }
        std::exception_ptr worker_error;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_done_.wait(lock, [this] { return remaining_workers_ == 0; });
            active_task_ = nullptr;
            active_threads_ = 1;
            worker_error = worker_error_;
            worker_error_ = nullptr;
        }
        if (main_error)
            std::rethrow_exception(main_error);
        if (worker_error)
            std::rethrow_exception(worker_error);
    }

private:
    void worker_loop(const std::size_t id)
    {
        std::uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(std::size_t, std::size_t)>* task = nullptr;
            std::size_t active = 1;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_work_.wait(lock, [this, seen_gen] {
                    return stop_ || generation_ != seen_gen;
                });
                if (stop_)
                    return;
                seen_gen = generation_;
                if (id < active_threads_ && active_task_ != nullptr) {
                    task = active_task_;
                    active = active_threads_;
                }
            }
            if (task != nullptr) {
                std::exception_ptr local_err;
                try {
                    (*task)(id, active);
                } catch (...) {
                    local_err = std::current_exception();
                }
                std::lock_guard<std::mutex> lock(mutex_);
                if (local_err && !worker_error_)
                    worker_error_ = local_err;
                if (--remaining_workers_ == 0)
                    cv_done_.notify_one();
            }
        }
    }

    std::size_t total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex run_mutex_;
    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(std::size_t, std::size_t)>* active_task_ = nullptr;
    std::exception_ptr worker_error_;
    std::size_t active_threads_ = 1;
    std::size_t remaining_workers_ = 0;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
};

SpatialTileHostPool& host_pool()
{
    static SpatialTileHostPool pool(compute_worker_count());
    return pool;
}

inline int floor_div(const int numerator, const int denominator) noexcept
{
    const int quotient = numerator / denominator;
    const int remainder = numerator % denominator;
    return quotient - ((remainder != 0 && remainder < 0) ? 1 : 0);
}

inline int flatten_bin(
    const int x, const int y, const int z,
    const int nx, const int ny) noexcept
{
    return static_cast<int>(
        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny)
            + static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx)
        + static_cast<std::size_t>(x));
}

std::uint64_t spread_bits_21(std::uint32_t value) noexcept
{
    std::uint64_t x = static_cast<std::uint64_t>(value & kMortonMaxCoord);
    x = (x | (x << 32)) & 0x001f00000000ffffULL;
    x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

double vec3_norm(const double v[3]) noexcept
{
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

void vec3_cross(const double a[3], const double b[3], double out[3]) noexcept
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

bool invert_3x3(const std::array<double, 9>& m, std::array<double, 9>& inv) noexcept
{
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    const double n0 = vec3_norm(&m[0]);
    const double n1 = vec3_norm(&m[3]);
    const double n2 = vec3_norm(&m[6]);
    const double scale = n0 * n1 * n2;
    if (!std::isfinite(det) || !(scale > 0.0)
        || std::abs(det) <= 1.0e-12 * scale)
        return false;
    const double inv_det = 1.0 / det;
    inv[0] = c00 * inv_det;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) * inv_det;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) * inv_det;
    inv[3] = c01 * inv_det;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) * inv_det;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) * inv_det;
    inv[6] = c02 * inv_det;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) * inv_det;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) * inv_det;
    for (const double value : inv)
        if (!std::isfinite(value))
            return false;
    return true;
}

void pick_orthonormal_perpendicular(const double v[3], double out[3]) noexcept
{
    const double ax = std::abs(v[0]);
    const double ay = std::abs(v[1]);
    const double az = std::abs(v[2]);
    double seed[3] = {0.0, 0.0, 0.0};
    if (ax <= ay && ax <= az)
        seed[0] = 1.0;
    else if (ay <= az)
        seed[1] = 1.0;
    else
        seed[2] = 1.0;
    vec3_cross(v, seed, out);
    const double norm = vec3_norm(out);
    if (norm > 0.0) {
        out[0] /= norm;
        out[1] /= norm;
        out[2] /= norm;
    }
}

void cap_bin_counts(
    std::array<int, 3>& bins, const std::size_t max_bins) noexcept
{
    auto product = [&]() -> std::size_t {
        return static_cast<std::size_t>(bins[0])
            * static_cast<std::size_t>(bins[1])
            * static_cast<std::size_t>(bins[2]);
    };
    while (product() > max_bins) {
        int widest = 0;
        if (bins[1] > bins[widest])
            widest = 1;
        if (bins[2] > bins[widest])
            widest = 2;
        if (bins[widest] <= 1)
            break;
        bins[widest] = std::max(1, bins[widest] / 2);
    }
}

template <bool RecordShifts, typename Callback>
void query_atom_neighbors(
    const SpatialCellList& cell_list,
    const int receiver,
    Callback&& callback)
{
    const int bins_x = cell_list.bins[0];
    const int bins_y = cell_list.bins[1];
    const int bins_z = cell_list.bins[2];
    const int reach_x = cell_list.stencil_reach[0];
    const int reach_y = cell_list.stencil_reach[1];
    const int reach_z = cell_list.stencil_reach[2];
    const bool pbc_x = cell_list.pbc[0];
    const bool pbc_y = cell_list.pbc[1];
    const bool pbc_z = cell_list.pbc[2];
    const int rec_bin = cell_list.atom_bins[static_cast<std::size_t>(receiver)];
    const int rec_x = rec_bin % bins_x;
    const int rec_y = (rec_bin / bins_x) % bins_y;
    const int rec_z = static_cast<int>(
        static_cast<std::size_t>(rec_bin)
        / (static_cast<std::size_t>(bins_x) * static_cast<std::size_t>(bins_y)));
    const double* const wpos = cell_list.wrapped_positions.data();
    const int* const wshifts = RecordShifts ? cell_list.wrap_shifts.data() : nullptr;
    const std::size_t r3 = 3 * static_cast<std::size_t>(receiver);
    const double rx = wpos[r3];
    const double ry = wpos[r3 + 1];
    const double rz = wpos[r3 + 2];
    const int rec_kx = RecordShifts ? wshifts[r3] : 0;
    const int rec_ky = RecordShifts ? wshifts[r3 + 1] : 0;
    const int rec_kz = RecordShifts ? wshifts[r3 + 2] : 0;
    const double* const basis = cell_list.basis.data();
    const double cutoff = cell_list.cutoff;
    const double cutoff_sq = cutoff * cutoff;
    const int* const bin_offsets = cell_list.bin_offsets.data();
    const int* const bin_atoms = cell_list.bin_atoms.data();

    for (int dz = -reach_z; dz <= reach_z; ++dz) {
        const int raw_z = rec_z + dz;
        int image_z = 0;
        int src_z = raw_z;
        if (pbc_z) {
            image_z = floor_div(raw_z, bins_z);
            src_z = raw_z - image_z * bins_z;
        } else if (raw_z < 0 || raw_z >= bins_z) {
            continue;
        }
        const double sz_x = static_cast<double>(image_z) * basis[6];
        const double sz_y = static_cast<double>(image_z) * basis[7];
        const double sz_z = static_cast<double>(image_z) * basis[8];
        for (int dy = -reach_y; dy <= reach_y; ++dy) {
            const int raw_y = rec_y + dy;
            int image_y = 0;
            int src_y = raw_y;
            if (pbc_y) {
                image_y = floor_div(raw_y, bins_y);
                src_y = raw_y - image_y * bins_y;
            } else if (raw_y < 0 || raw_y >= bins_y) {
                continue;
            }
            const double syz_x = sz_x + static_cast<double>(image_y) * basis[3];
            const double syz_y = sz_y + static_cast<double>(image_y) * basis[4];
            const double syz_z = sz_z + static_cast<double>(image_y) * basis[5];
            const std::size_t zy_base =
                (static_cast<std::size_t>(src_z) * static_cast<std::size_t>(bins_y)
                    + static_cast<std::size_t>(src_y))
                * static_cast<std::size_t>(bins_x);
            for (int dx = -reach_x; dx <= reach_x; ++dx) {
                const int raw_x = rec_x + dx;
                int image_x = 0;
                int src_x = raw_x;
                if (pbc_x) {
                    image_x = floor_div(raw_x, bins_x);
                    src_x = raw_x - image_x * bins_x;
                } else if (raw_x < 0 || raw_x >= bins_x) {
                    continue;
                }
                const double shift_x = syz_x + static_cast<double>(image_x) * basis[0];
                const double shift_y = syz_y + static_cast<double>(image_x) * basis[1];
                const double shift_z = syz_z + static_cast<double>(image_x) * basis[2];
                const std::size_t src_bin = zy_base + static_cast<std::size_t>(src_x);
                const int begin = bin_offsets[src_bin];
                const int end = bin_offsets[src_bin + 1];
                const bool zero_image = (image_x == 0 && image_y == 0 && image_z == 0);
                for (int slot = begin; slot < end; ++slot) {
                    const int source = bin_atoms[slot];
                    if (source == receiver && zero_image)
                        continue;
                    const std::size_t s3 = 3 * static_cast<std::size_t>(source);
                    const double vx = wpos[s3] - rx + shift_x;
                    const double vy = wpos[s3 + 1] - ry + shift_y;
                    const double vz = wpos[s3 + 2] - rz + shift_z;
                    const double dist_sq = vx * vx + vy * vy + vz * vz;
                    if (!(dist_sq > 0.0) || dist_sq >= cutoff_sq)
                        continue;
                    const double dist = std::sqrt(dist_sq);
                    if (!(dist < cutoff))
                        continue;
                    if constexpr (RecordShifts) {
                        const int sx = image_x - wshifts[s3] + rec_kx;
                        const int sy = image_y - wshifts[s3 + 1] + rec_ky;
                        const int sz = image_z - wshifts[s3 + 2] + rec_kz;
                        callback(source, sx, sy, sz, vx, vy, vz, dist);
                    } else {
                        callback(source, 0, 0, 0, vx, vy, vz, dist);
                    }
                }
            }
        }
    }
}

void append_species_groups(
    const std::vector<int>& types,
    const int range_begin,
    const int range_end,
    std::vector<int>& group_offsets,
    std::vector<int>& group_types)
{
    if (range_end <= range_begin)
        return;
    int current_type = types[static_cast<std::size_t>(range_begin)];
    group_offsets.push_back(range_begin);
    group_types.push_back(current_type);
    for (int row = range_begin + 1; row < range_end; ++row) {
        const int row_type = types[static_cast<std::size_t>(row)];
        if (row_type != current_type) {
            current_type = row_type;
            group_offsets.push_back(row);
            group_types.push_back(current_type);
        }
    }
}

} // namespace

std::size_t spatial_tile_host_worker_count() noexcept
{
    return host_pool().num_threads();
}

std::uint64_t spatial_morton_encode_3d(
    const std::uint32_t x, const std::uint32_t y, const std::uint32_t z) noexcept
{
    return spread_bits_21(x)
        | (spread_bits_21(y) << 1)
        | (spread_bits_21(z) << 2);
}

std::size_t SpatialCellList::persistent_bytes() const noexcept
{
    return wrapped_positions.size() * sizeof(double)
        + wrap_shifts.size() * sizeof(int)
        + atom_types.size() * sizeof(int)
        + atom_bins.size() * sizeof(int)
        + morton_keys.size() * sizeof(std::uint64_t)
        + bin_offsets.size() * sizeof(int)
        + bin_atoms.size() * sizeof(int);
}

double SpatialCellList::sample_mean_degree(
    const std::size_t sample_count) const
{
    const int owned = (num_owned >= 0) ? num_owned : num_atoms;
    if (owned <= 0)
        return 0.0;
    const std::size_t n = static_cast<std::size_t>(owned);
    const std::size_t count = std::min<std::size_t>(n, std::max<std::size_t>(1, sample_count));
    const std::size_t stride = std::max<std::size_t>(1, n / count);
    std::size_t sampled = 0;
    std::size_t total_edges = 0;
    for (std::size_t i = 0; i < n && sampled < count; i += stride, ++sampled) {
        query_atom_neighbors<false>(
            *this, static_cast<int>(i),
            [&](int, int, int, int, double, double, double, double) { ++total_edges; });
    }
    return sampled > 0
        ? static_cast<double>(total_edges) / static_cast<double>(sampled)
        : 0.0;
}

void build_spatial_cell_list_into(
    const std::span<const double> positions,
    const std::span<const int> node_types,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const double cutoff,
    const int num_species,
    SpatialCellList& result,
    const int num_owned_atoms)
{
    if (positions.size() % 3 != 0)
        throw std::invalid_argument(
            "tile-v4 positions length must be a multiple of 3.");
    const std::size_t num_atoms_size = positions.size() / 3;
    if (node_types.size() != num_atoms_size)
        throw std::invalid_argument(
            "tile-v4 node_types length does not match positions.");
    if (cell.size() != 9)
        throw std::invalid_argument(
            "tile-v4 cell must contain 9 elements (3x3).");
    if (pbc.size() != 3)
        throw std::invalid_argument(
            "tile-v4 pbc must contain 3 elements.");
    if (!std::isfinite(cutoff) || !(cutoff > 0.0))
        throw std::invalid_argument(
            "tile-v4 cutoff must be finite and positive.");
    if (num_atoms_size >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "tile-v4 atom count exceeds 32-bit indexing.");
    for (const double value : cell)
        if (!std::isfinite(value))
            throw std::invalid_argument(
                "tile-v4 cell entries must be finite.");

    const int num_atoms = static_cast<int>(num_atoms_size);
    if (num_owned_atoms < -1)
        throw std::invalid_argument(
            "tile-v4 num_owned_atoms must be -1 (all owned) or non-negative.");
    const int resolved_owned = (num_owned_atoms == -1) ? num_atoms : num_owned_atoms;
    if (resolved_owned > num_atoms)
        throw std::invalid_argument(
            "tile-v4 num_owned_atoms cannot exceed total atom count.");
    if (resolved_owned < num_atoms
        && (pbc[0] != 0 || pbc[1] != 0 || pbc[2] != 0))
        throw std::invalid_argument(
            "tile-v4 owned-plus-ghost mode requires non-periodic pbc=(0,0,0) "
            "because periodic images are already materialized as explicit ghosts.");

    result.num_atoms = num_atoms;
    result.num_owned = resolved_owned;
    result.cutoff = cutoff;
    for (int axis = 0; axis < 3; ++axis)
        result.pbc[axis] = (pbc[axis] != 0);
    result.any_periodic = result.pbc[0] || result.pbc[1] || result.pbc[2];
    result.all_periodic = result.pbc[0] && result.pbc[1] && result.pbc[2];
    std::copy(cell.begin(), cell.end(), result.cell.begin());
    result.atom_types.assign(node_types.begin(), node_types.end());

    if (num_atoms == 0) {
        result.wrapped_positions.clear();
        result.wrap_shifts.clear();
        result.atom_bins.clear();
        result.morton_keys.clear();
        result.bin_atoms.clear();
        result.bin_offsets.assign(1, 0);
        result.bins = {1, 1, 1};
        result.stencil_reach = {1, 1, 1};
        result.estimated_density = 0.0;
        return;
    }

    // Build invertible coordinate basis for binning.
    result.basis = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    result.inv_basis = result.basis;
    if (result.any_periodic) {
        if (invert_3x3(result.cell, result.inv_basis)) {
            result.basis = result.cell;
        } else if (result.all_periodic) {
            throw std::invalid_argument(
                "tile-v4 requires an invertible cell for a periodic system.");
        } else {
            int periodic_axes[3] = {};
            int periodic_count = 0;
            int nonperiodic_axes[3] = {};
            int nonperiodic_count = 0;
            for (int axis = 0; axis < 3; ++axis) {
                if (result.pbc[axis])
                    periodic_axes[periodic_count++] = axis;
                else
                    nonperiodic_axes[nonperiodic_count++] = axis;
            }
            for (int i = 0; i < periodic_count; ++i) {
                const int axis = periodic_axes[i];
                for (int c = 0; c < 3; ++c)
                    result.basis[3 * axis + c] = result.cell[3 * axis + c];
            }
            if (periodic_count == 1) {
                const int p0 = periodic_axes[0];
                const double* v0 = &result.basis[3 * p0];
                if (!(vec3_norm(v0) > 0.0))
                    throw std::invalid_argument(
                        "tile-v4 periodic lattice vector must be nonzero.");
                double u1[3], u2[3];
                pick_orthonormal_perpendicular(v0, u1);
                vec3_cross(v0, u1, u2);
                const double u2n = vec3_norm(u2);
                for (int c = 0; c < 3; ++c) {
                    result.basis[3 * nonperiodic_axes[0] + c] = u1[c];
                    result.basis[3 * nonperiodic_axes[1] + c] = u2[c] / u2n;
                }
            } else if (periodic_count == 2) {
                const int p0 = periodic_axes[0];
                const int p1 = periodic_axes[1];
                double normal[3];
                vec3_cross(&result.basis[3 * p0], &result.basis[3 * p1], normal);
                const double n = vec3_norm(normal);
                if (!(n > 0.0))
                    throw std::invalid_argument(
                        "tile-v4 periodic lattice vectors must be linearly independent.");
                for (int c = 0; c < 3; ++c)
                    result.basis[3 * nonperiodic_axes[0] + c] = normal[c] / n;
            }
            if (!invert_3x3(result.basis, result.inv_basis))
                throw std::invalid_argument(
                    "tile-v4 could not construct an invertible coordinate basis.");
        }
    }

    // Validate positions + species and compute wrapped coordinates + wrap shifts
    // in parallel when large.
    result.wrapped_positions.resize(3 * num_atoms_size);
    result.wrap_shifts.resize(3 * num_atoms_size);
    result.scratch_frac_coords.resize(3 * num_atoms_size);

    auto& pool = host_pool();
    const std::size_t n_threads = (num_atoms_size >= 1024)
        ? pool.num_threads() : 1u;

    std::vector<int> bad_pos(n_threads, 0);
    std::vector<int> bad_species(n_threads, 0);
    std::vector<std::array<double, 3>> thread_min(
        n_threads, {
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()});
    std::vector<std::array<double, 3>> thread_max(
        n_threads, {
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()});

    const double* const pos_ptr = positions.data();
    const int* const type_ptr = node_types.data();
    double* const wpos_ptr = result.wrapped_positions.data();
    int* const wshift_ptr = result.wrap_shifts.data();
    double* const frac_ptr = result.scratch_frac_coords.data();
    const bool any_pbc = result.any_periodic;
    const auto pbc_arr = result.pbc;
    const auto basis = result.basis;
    const auto inv_basis = result.inv_basis;

    pool.parallel_run(n_threads, [&](const std::size_t tid, const std::size_t nt) {
        const std::size_t begin = (num_atoms_size * tid) / nt;
        const std::size_t end = (num_atoms_size * (tid + 1)) / nt;
        int local_bad_pos = 0;
        int local_bad_species = 0;
        std::array<double, 3> lmin = thread_min[tid];
        std::array<double, 3> lmax = thread_max[tid];
        for (std::size_t atom = begin; atom < end; ++atom) {
            const int sp = type_ptr[atom];
            if (sp < 0 || sp >= num_species)
                local_bad_species = 1;
            const std::size_t a3 = 3 * atom;
            const double px = pos_ptr[a3];
            const double py = pos_ptr[a3 + 1];
            const double pz = pos_ptr[a3 + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                local_bad_pos = 1;
                continue;
            }
            double f[3];
            if (!any_pbc) {
                f[0] = px;
                f[1] = py;
                f[2] = pz;
                wpos_ptr[a3] = px;
                wpos_ptr[a3 + 1] = py;
                wpos_ptr[a3 + 2] = pz;
                wshift_ptr[a3] = 0;
                wshift_ptr[a3 + 1] = 0;
                wshift_ptr[a3 + 2] = 0;
            } else {
                int k[3] = {0, 0, 0};
                for (int axis = 0; axis < 3; ++axis) {
                    const double raw = px * inv_basis[axis]
                        + py * inv_basis[3 + axis]
                        + pz * inv_basis[6 + axis];
                    double val = raw;
                    if (pbc_arr[axis]) {
                        const double fl = std::floor(raw);
                        if (!std::isfinite(fl) || std::abs(fl) > 1.0e9) {
                            local_bad_pos = 1;
                            val = 0.0;
                            k[axis] = 0;
                        } else {
                            int ki = static_cast<int>(fl);
                            val = raw - fl;
                            if (val >= 1.0) {
                                val -= 1.0;
                                ki += 1;
                            } else if (val < 0.0) {
                                val = 0.0;
                            }
                            k[axis] = ki;
                        }
                    }
                    f[axis] = val;
                }
                wshift_ptr[a3] = k[0];
                wshift_ptr[a3 + 1] = k[1];
                wshift_ptr[a3 + 2] = k[2];
                for (int c = 0; c < 3; ++c) {
                    wpos_ptr[a3 + c] =
                        f[0] * basis[c]
                        + f[1] * basis[3 + c]
                        + f[2] * basis[6 + c];
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                frac_ptr[a3 + axis] = f[axis];
                if (f[axis] < lmin[axis])
                    lmin[axis] = f[axis];
                if (f[axis] > lmax[axis])
                    lmax[axis] = f[axis];
            }
        }
        bad_pos[tid] = local_bad_pos;
        bad_species[tid] = local_bad_species;
        thread_min[tid] = lmin;
        thread_max[tid] = lmax;
    });

    for (std::size_t t = 0; t < n_threads; ++t) {
        if (bad_pos[t])
            throw std::invalid_argument("tile-v4 positions must be finite.");
        if (bad_species[t])
            throw std::invalid_argument(
                "tile-v4 node_types contains an out-of-range species index.");
    }

    std::array<double, 3> coord_min = thread_min[0];
    std::array<double, 3> coord_max = thread_max[0];
    for (std::size_t t = 1; t < n_threads; ++t) {
        for (int axis = 0; axis < 3; ++axis) {
            if (thread_min[t][axis] < coord_min[axis])
                coord_min[axis] = thread_min[t][axis];
            if (thread_max[t][axis] > coord_max[axis])
                coord_max[axis] = thread_max[t][axis];
        }
    }

    // Choose bin counts and exact stencil reach per axis.
    std::array<double, 3> inv_norm{};
    for (int axis = 0; axis < 3; ++axis) {
        const double c0 = result.inv_basis[axis];
        const double c1 = result.inv_basis[3 + axis];
        const double c2 = result.inv_basis[6 + axis];
        inv_norm[axis] = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
    }

    std::array<double, 3> axis_span{};
    for (int axis = 0; axis < 3; ++axis) {
        if (result.pbc[axis]) {
            result.origin[axis] = 0.0;
            axis_span[axis] = 1.0;
            const double face_height = 1.0 / inv_norm[axis];
            const double raw_bins = std::floor(face_height / cutoff);
            result.bins[axis] = raw_bins >= static_cast<double>(
                    std::numeric_limits<int>::max() / 4)
                ? std::numeric_limits<int>::max() / 4
                : std::max(1, static_cast<int>(raw_bins));
        } else {
            result.origin[axis] = coord_min[axis];
            const double span = std::max(0.0, coord_max[axis] - coord_min[axis]);
            const double f_cutoff = cutoff * inv_norm[axis];
            axis_span[axis] = std::max(span, f_cutoff);
            const double raw_bins = f_cutoff > 0.0
                ? std::floor(span / f_cutoff) : 1.0;
            result.bins[axis] = raw_bins >= static_cast<double>(
                    std::numeric_limits<int>::max() / 4)
                ? std::numeric_limits<int>::max() / 4
                : std::max(1, static_cast<int>(raw_bins));
        }
    }

    // Keep cell-list memory strictly O(N) even for sparse vacuum boxes.
    const std::size_t max_bins = std::max<std::size_t>(4096, 8 * num_atoms_size);
    cap_bin_counts(result.bins, max_bins);

    for (int axis = 0; axis < 3; ++axis) {
        const double f_cutoff = cutoff * inv_norm[axis];
        if (result.pbc[axis]) {
            result.bin_size[axis] = 1.0 / static_cast<double>(result.bins[axis]);
            // Minimum fractional separation between bin b and bin b+d (d >= 1)
            // is (d - 1) * bin_size; candidates exist iff (d - 1)*bin_size < f_cutoff,
            // i.e., d <= ceil(f_cutoff / bin_size). A tiny 1e-12 guard covers
            // floating-point boundary rounding without inflating 3x3x3 to 5x5x5.
            const double reach = std::ceil(
                f_cutoff * static_cast<double>(result.bins[axis]) + 1.0e-12);
            if (reach >= static_cast<double>(std::numeric_limits<int>::max() / 2))
                throw std::length_error(
                    "tile-v4 periodic stencil reach exceeds 32-bit indexing.");
            result.stencil_reach[axis] = std::max(1, static_cast<int>(reach));
        } else {
            result.bin_size[axis] = axis_span[axis]
                / static_cast<double>(result.bins[axis]);
            if (!(result.bin_size[axis] > 0.0))
                result.bin_size[axis] = std::max(f_cutoff, 1.0);
            const double reach = std::ceil(
                f_cutoff / result.bin_size[axis] + 1.0e-12);
            result.stencil_reach[axis] = std::min(
                result.bins[axis],
                std::max(1, static_cast<int>(reach)));
        }
    }

    // Estimate volume & number density for the tile planner.
    double volume = 0.0;
    if (result.all_periodic) {
        const auto& m = result.cell;
        const double det =
            m[0] * (m[4] * m[8] - m[5] * m[7])
            + m[1] * (m[5] * m[6] - m[3] * m[8])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        volume = std::abs(det);
    } else {
        double bx = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double physical_span = axis_span[axis] / inv_norm[axis];
            bx *= std::max(physical_span, cutoff);
        }
        volume = bx;
    }
    result.estimated_density = volume > 0.0
        ? static_cast<double>(num_atoms) / volume
        : 0.1;

    // Bin atoms and compute physically isotropic 63-bit Morton keys.
    double max_physical_span = 0.0;
    for (int axis = 0; axis < 3; ++axis)
        max_physical_span = std::max(
            max_physical_span, axis_span[axis] / inv_norm[axis]);

    const std::size_t num_bins =
        static_cast<std::size_t>(result.bins[0])
        * static_cast<std::size_t>(result.bins[1])
        * static_cast<std::size_t>(result.bins[2]);
    result.atom_bins.resize(num_atoms_size);
    result.morton_keys.resize(num_atoms_size);

    const std::array<double, 3> inv_bin_size = {
        1.0 / result.bin_size[0],
        1.0 / result.bin_size[1],
        1.0 / result.bin_size[2]};
    const std::array<double, 3> morton_scale = {
        max_physical_span > 0.0
            ? static_cast<double>(kMortonMaxCoord) / (inv_norm[0] * max_physical_span) : 0.0,
        max_physical_span > 0.0
            ? static_cast<double>(kMortonMaxCoord) / (inv_norm[1] * max_physical_span) : 0.0,
        max_physical_span > 0.0
            ? static_cast<double>(kMortonMaxCoord) / (inv_norm[2] * max_physical_span) : 0.0};
    const auto origin = result.origin;
    const auto bins = result.bins;
    int* const atom_bins_ptr = result.atom_bins.data();
    std::uint64_t* const morton_ptr = result.morton_keys.data();

    pool.parallel_run(n_threads, [&](const std::size_t tid, const std::size_t nt) {
        const std::size_t begin = (num_atoms_size * tid) / nt;
        const std::size_t end = (num_atoms_size * (tid + 1)) / nt;
        for (std::size_t atom = begin; atom < end; ++atom) {
            const std::size_t a3 = 3 * atom;
            int b[3];
            std::uint32_t q[3];
            for (int axis = 0; axis < 3; ++axis) {
                const double rel = frac_ptr[a3 + axis] - origin[axis];
                b[axis] = std::clamp(
                    static_cast<int>(std::floor(rel * inv_bin_size[axis])),
                    0, bins[axis] - 1);
                const double scaled = rel * morton_scale[axis];
                q[axis] = static_cast<std::uint32_t>(
                    std::clamp(scaled, 0.0, static_cast<double>(kMortonMaxCoord)));
            }
            atom_bins_ptr[atom] = flatten_bin(b[0], b[1], b[2], bins[0], bins[1]);
            morton_ptr[atom] = spatial_morton_encode_3d(q[0], q[1], q[2]);
        }
    });

    result.scratch_bin_counts.assign(num_bins, 0);
    int* const counts_ptr = result.scratch_bin_counts.data();
    for (std::size_t atom = 0; atom < num_atoms_size; ++atom)
        ++counts_ptr[static_cast<std::size_t>(atom_bins_ptr[atom])];

    result.bin_offsets.resize(num_bins + 1);
    int running = 0;
    for (std::size_t bin = 0; bin < num_bins; ++bin) {
        result.bin_offsets[bin] = running;
        running += counts_ptr[bin];
    }
    result.bin_offsets[num_bins] = running;

    result.scratch_bin_cursors.assign(
        result.bin_offsets.begin(),
        result.bin_offsets.begin() + static_cast<std::ptrdiff_t>(num_bins));
    result.bin_atoms.resize(num_atoms_size);
    int* const cursors_ptr = result.scratch_bin_cursors.data();
    int* const bin_atoms_ptr = result.bin_atoms.data();
    for (int atom = 0; atom < num_atoms; ++atom) {
        const std::size_t bin = static_cast<std::size_t>(
            atom_bins_ptr[static_cast<std::size_t>(atom)]);
        bin_atoms_ptr[static_cast<std::size_t>(cursors_ptr[bin]++)] = atom;
    }
}

SpatialCellList build_spatial_cell_list(
    const std::span<const double> positions,
    const std::span<const int> node_types,
    const std::span<const double> cell,
    const std::span<const int> pbc,
    const double cutoff,
    const int num_species,
    const int num_owned_atoms)
{
    SpatialCellList result;
    build_spatial_cell_list_into(
        positions, node_types, cell, pbc, cutoff, num_species, result,
        num_owned_atoms);
    return result;
}

std::int64_t plan_spatial_tile_atoms(
    const SpatialCellList& cell_list,
    const int num_layers,
    const std::size_t per_active_node_bytes,
    const std::size_t per_edge_bytes,
    const std::int64_t requested_tile_atoms,
    const std::size_t memory_budget_bytes,
    const std::int64_t default_auto_tile_atoms)
{
    if (num_layers < 1 || num_layers > SpatialTileGraph::kMaxLayers)
        throw std::invalid_argument(
            "tile-v4 tile planner supports 1-, 2-, and 3-layer models only.");
    if (requested_tile_atoms < 0)
        throw std::invalid_argument(
            "tile-v4 tile_atoms must be non-negative (0 selects automatic planning).");
    const std::int64_t num_owned = static_cast<std::int64_t>(cell_list.num_owned);
    const std::int64_t num_total = static_cast<std::int64_t>(cell_list.num_atoms);
    if (num_owned == 0)
        return 0;
    if (requested_tile_atoms > 0)
        return std::min(requested_tile_atoms, num_owned);
    if (memory_budget_bytes == 0) {
        const std::int64_t auto_cap = std::max<std::int64_t>(1, default_auto_tile_atoms);
        return std::min(auto_cap, num_owned);
    }

    const double mean_degree = std::max(1.0, cell_list.sample_mean_degree(32));
    const double rho = std::max(1.0e-6, cell_list.estimated_density);
    const double r_cut = cell_list.cutoff;
    const auto estimate_tile_bytes = [&](const std::int64_t tile_atoms) -> double {
        double active_nodes = static_cast<double>(tile_atoms);
        if (num_layers > 1) {
            const double side = std::cbrt(active_nodes / rho);
            const double expanded =
                side + 2.0 * static_cast<double>(num_layers - 1) * r_cut;
            const double halo_estimate = rho * expanded * expanded * expanded;
            active_nodes = std::min(
                static_cast<double>(num_total),
                std::max(active_nodes, halo_estimate));
        }
        const double active_edges = active_nodes * mean_degree;
        return active_nodes * static_cast<double>(per_active_node_bytes)
            + active_edges * static_cast<double>(per_edge_bytes);
    };

    const double budget = static_cast<double>(memory_budget_bytes);
    const double min_bytes = estimate_tile_bytes(1);
    if (min_bytes > budget)
        throw std::invalid_argument(
            "tile-v4 memory_budget_bytes (" + std::to_string(memory_budget_bytes)
            + ") is smaller than the estimated minimum 1-atom tile workspace ("
            + std::to_string(static_cast<std::size_t>(std::ceil(min_bytes)))
            + " bytes).");

    std::int64_t lo = 1;
    std::int64_t hi = num_owned;
    while (lo < hi) {
        const std::int64_t mid = lo + (hi - lo + 1) / 2;
        if (estimate_tile_bytes(mid) <= budget)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

void partition_spatial_morton_tiles_into(
    const SpatialCellList& cell_list,
    const std::int64_t tile_atoms,
    SpatialTilePartition& partition)
{
    if (cell_list.num_owned > 0 && tile_atoms <= 0)
        throw std::invalid_argument(
            "tile-v4 tile_atoms must be positive for a nonempty structure.");
    const std::size_t n = static_cast<std::size_t>(cell_list.num_owned);
    partition.ordered_atoms.resize(n);
    std::iota(partition.ordered_atoms.begin(), partition.ordered_atoms.end(), 0);
    // Single-tile case covers all atoms [0, N), so Morton sorting is a no-op
    // on tile membership and we can skip the O(N log N) sort cleanly.
    if (n > 0 && static_cast<std::size_t>(tile_atoms) < n) {
        const std::uint64_t* const keys = cell_list.morton_keys.data();
        std::sort(
            partition.ordered_atoms.begin(),
            partition.ordered_atoms.end(),
            [keys](const int left, const int right) {
                const std::uint64_t lk = keys[static_cast<std::size_t>(left)];
                const std::uint64_t rk = keys[static_cast<std::size_t>(right)];
                if (lk != rk)
                    return lk < rk;
                return left < right;
            });
    }
    partition.tile_offsets.clear();
    partition.tile_offsets.push_back(0);
    if (n == 0)
        return;
    const std::size_t step = static_cast<std::size_t>(tile_atoms);
    for (std::size_t offset = 0; offset < n; ) {
        offset = std::min(n, offset + step);
        partition.tile_offsets.push_back(offset);
    }
}

SpatialTilePartition partition_spatial_morton_tiles(
    const SpatialCellList& cell_list,
    const std::int64_t tile_atoms)
{
    SpatialTilePartition partition;
    partition_spatial_morton_tiles_into(cell_list, tile_atoms, partition);
    return partition;
}

void partition_periodic_verlet_tiles_into(
    const SpatialCellList& cell_list,
    const std::int64_t tile_atoms,
    SpatialTilePartition& partition)
{
    if (tile_atoms <= 0)
        throw std::invalid_argument("tile-v4 tile_atoms must be positive.");
    const std::size_t n = static_cast<std::size_t>(
        cell_list.num_owned >= 0 ? cell_list.num_owned : cell_list.num_atoms);
    auto& atoms = partition.ordered_atoms;
    auto& offsets = partition.tile_offsets;
    atoms.resize(n);
    std::iota(atoms.begin(), atoms.end(), 0);
    offsets.clear();
    if (n == 0) {
        offsets.push_back(0);
        return;
    }
    const std::size_t capacity = static_cast<std::size_t>(tile_atoms);
    const std::size_t count = (n + capacity - 1u) / capacity;
    offsets.resize(count + 1u);
    for (std::size_t i = 0; i <= count; ++i)
        offsets[i] = (i * n) / count;
    if (count <= 1u)
        return;

    // The height normal to each lattice face also handles skewed triclinic cells.
    std::array<double, 3> height{};
    const auto& inv = cell_list.inv_basis;
    for (int a = 0; a < 3; ++a) {
        const double h = std::hypot(inv[a], inv[a + 3], inv[a + 6]);
        height[static_cast<std::size_t>(a)] = h > 0.0 ? 1.0 / h : 1.0;
    }
    const auto& frac = cell_list.scratch_frac_coords;
    const double cutoff = cell_list.cutoff;
    const auto split = [&](auto&& recurse, const std::size_t first,
                           const std::size_t last,
                           std::array<double, 3> width) -> void {
        if (last - first <= 1u)
            return;
        // Cutting an unbroken periodic axis creates two interfaces; subsequent
        // cuts create one while reusing the existing halo on both ends.
        const auto score = [&](const int a) {
            const double w = width[static_cast<std::size_t>(a)];
            const double h = height[static_cast<std::size_t>(a)];
            return w == h ? 0.5 * w : w + std::min(w, 2.0 * cutoff);
        };
        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (score(a) > score(axis))
                axis = a;
        const std::size_t mid = first + (last - first) / 2u;
        std::nth_element(
            atoms.begin() + static_cast<std::ptrdiff_t>(offsets[first]),
            atoms.begin() + static_cast<std::ptrdiff_t>(offsets[mid]),
            atoms.begin() + static_cast<std::ptrdiff_t>(offsets[last]),
            [&](const int i, const int j) {
                const double x = frac[3u * static_cast<std::size_t>(i) + static_cast<std::size_t>(axis)];
                const double y = frac[3u * static_cast<std::size_t>(j) + static_cast<std::size_t>(axis)];
                return x == y ? i < j : x < y;
            });
        auto left = width;
        left[static_cast<std::size_t>(axis)] *=
            static_cast<double>(mid - first) / static_cast<double>(last - first);
        width[static_cast<std::size_t>(axis)] -= left[static_cast<std::size_t>(axis)];
        recurse(recurse, first, mid, left);
        recurse(recurse, mid, last, width);
    };
    split(split, 0, count, height);
}

void SpatialTileBuilderScratch::prepare(const std::size_t num_atoms)
{
    if (stamp.size() < num_atoms) {
        stamp.assign(num_atoms, 0);
        local_id.assign(num_atoms, -1);
        current_stamp = 0;
    }
}

std::uint32_t SpatialTileBuilderScratch::next_stamp()
{
    ++current_stamp;
    if (current_stamp == 0) {
        std::fill(stamp.begin(), stamp.end(), 0);
        current_stamp = 1;
    }
    return current_stamp;
}

std::size_t SpatialTileBuilderScratch::bytes() const noexcept
{
    return stamp.size() * sizeof(std::uint32_t)
        + local_id.size() * sizeof(int);
}

void check_spatial_shell(
    const SpatialCellList& cells,
    const std::span<const int> receivers,
    const std::span<const int> degrees,
    std::size_t edge,
    const SpatialTileGraph& tile)
{
    for (std::size_t row = 0; row < receivers.size(); ++row) {
        const std::size_t end = edge + static_cast<std::size_t>(degrees[row]);
        query_atom_neighbors<true>(
            cells, receivers[row],
            [&](const int src, const int sx, const int sy, const int sz,
                const double x, const double y, const double z, const double r) {
                if (edge >= end
                    || tile.neigh_indices[edge] != src
                    || tile.xyz[3 * edge] != x
                    || tile.xyz[3 * edge + 1] != y
                    || tile.xyz[3 * edge + 2] != z
                    || tile.radii[edge] != r
                    || (tile.has_shifts
                        && (tile.edge_shifts[3 * edge] != sx
                            || tile.edge_shifts[3 * edge + 1] != sy
                            || tile.edge_shifts[3 * edge + 2] != sz))) {
                    throw std::runtime_error("tile-v4 spatial edge mismatch");
                }
                ++edge;
            });
        if (edge != end)
            throw std::runtime_error("tile-v4 spatial degree mismatch");
    }
}

void build_spatial_tile_graph(
    const SpatialCellList& cell_list,
    const std::span<const int> owned_atoms,
    const int num_layers,
    SpatialTileBuilderScratch& scratch,
    SpatialTileGraph& out,
    const bool record_shifts,
    const bool allow_parallel,
    SpatialTileSearch* const search)
{
    if (num_layers < 1 || num_layers > SpatialTileGraph::kMaxLayers)
        throw std::invalid_argument(
            "tile-v4 tile builder supports 1-, 2-, and 3-layer models only.");
    out.num_layers = num_layers;
    out.num_owned = 0;
    out.num_active = 0;
    out.num_features = 0;
    out.num_owned_edges = 0;
    out.num_total_edges = 0;
    out.has_shifts = record_shifts;
    out.shell_offsets.fill(0);
    out.layer_active_nodes.fill(0);
    out.layer_edge_counts.fill(0);
    out.local_to_global.clear();
    out.node_types.clear();
    out.feature_types.clear();
    out.row_group_offsets.clear();
    out.row_group_types.clear();
    out.num_neigh.clear();
    out.first_neigh.clear();
    out.neigh_indices.clear();
    out.neigh_types.clear();
    out.xyz.clear();
    out.radii.clear();
    out.edge_shifts.clear();
    out.edge_receivers.clear();

    if (owned_atoms.empty())
        return;

    using RawEdge = SpatialTileBuilderScratch::RawEdge;

    scratch.prepare(static_cast<std::size_t>(cell_list.num_atoms));
    const std::uint32_t tile_stamp = scratch.next_stamp();
    const int* const atom_types = cell_list.atom_types.data();

    const auto sort_by_species_then_id = [atom_types](std::vector<int>& atoms) {
        std::sort(
            atoms.begin(), atoms.end(),
            [atom_types](const int left, const int right) {
                const int lt = atom_types[static_cast<std::size_t>(left)];
                const int rt = atom_types[static_cast<std::size_t>(right)];
                if (lt != rt)
                    return lt < rt;
                return left < right;
            });
    };

    for (int s = 0; s < SpatialTileGraph::kMaxLayers; ++s) {
        scratch.shell_globals[static_cast<std::size_t>(s)].clear();
        scratch.shell_degrees[static_cast<std::size_t>(s)].clear();
        scratch.shell_edges[static_cast<std::size_t>(s)].clear();
    }

    // Shell 0: owned atoms sorted stably by (species, global_id).
    auto& owned_sorted = scratch.shell_globals[0];
    owned_sorted.assign(owned_atoms.begin(), owned_atoms.end());
    sort_by_species_then_id(owned_sorted);

    const int num_owned = static_cast<int>(owned_sorted.size());
    const std::size_t num_owned_sz = static_cast<std::size_t>(num_owned);
    const std::size_t reserve_factor =
        num_layers == 1 ? 2u : (num_layers == 2 ? 4u : 8u);
    out.local_to_global.reserve(num_owned_sz * reserve_factor);
    for (int i = 0; i < num_owned; ++i) {
        const int g = owned_sorted[static_cast<std::size_t>(i)];
        scratch.stamp[static_cast<std::size_t>(g)] = tile_stamp;
        scratch.local_id[static_cast<std::size_t>(g)] = i;
        out.local_to_global.push_back(g);
    }
    out.shell_offsets[0] = num_owned;

    auto& pool = host_pool();
    const std::size_t max_threads = allow_parallel ? pool.num_threads() : 1u;

    auto collect_edges_parallel = [&](
        const std::vector<int>& receivers,
        std::vector<int>& degrees,
        std::vector<RawEdge>& flat_edges) {
        const std::size_t n_rec = receivers.size();
        degrees.resize(n_rec);
        const std::size_t nt = (n_rec >= 512 && max_threads > 1) ? max_threads : 1u;
        if (nt == 1) {
            flat_edges.clear();
            if (flat_edges.capacity() < n_rec * 32u)
                flat_edges.reserve(n_rec * 32u);
            auto emit = [&](const int g_src, const int sx, const int sy, const int sz,
                            const double dx, const double dy, const double dz,
                            const double dist) {
                flat_edges.push_back({g_src, sx, sy, sz, dx, dy, dz, dist});
            };
            for (std::size_t i = 0; i < n_rec; ++i) {
                const std::size_t before = flat_edges.size();
                if (record_shifts)
                    query_atom_neighbors<true>(cell_list, receivers[i], emit);
                else
                    query_atom_neighbors<false>(cell_list, receivers[i], emit);
                degrees[i] = static_cast<int>(flat_edges.size() - before);
            }
            return;
        }
        if (scratch.thread_edges.size() < nt)
            scratch.thread_edges.resize(nt);
        pool.parallel_run(nt, [&](const std::size_t tid, const std::size_t active_nt) {
            const std::size_t begin = (n_rec * tid) / active_nt;
            const std::size_t end = (n_rec * (tid + 1)) / active_nt;
            auto& local_buf = scratch.thread_edges[tid];
            local_buf.clear();
            if (local_buf.capacity() < (end - begin) * 32u)
                local_buf.reserve((end - begin) * 32u);
            auto emit = [&](const int g_src, const int sx, const int sy, const int sz,
                            const double dx, const double dy, const double dz,
                            const double dist) {
                local_buf.push_back({g_src, sx, sy, sz, dx, dy, dz, dist});
            };
            for (std::size_t i = begin; i < end; ++i) {
                const std::size_t before = local_buf.size();
                if (record_shifts)
                    query_atom_neighbors<true>(cell_list, receivers[i], emit);
                else
                    query_atom_neighbors<false>(cell_list, receivers[i], emit);
                degrees[i] = static_cast<int>(local_buf.size() - before);
            }
        });
        scratch.thread_offsets.resize(nt + 1);
        std::size_t total = 0;
        for (std::size_t t = 0; t < nt; ++t) {
            scratch.thread_offsets[t] = total;
            total += scratch.thread_edges[t].size();
        }
        scratch.thread_offsets[nt] = total;
        flat_edges.resize(total);
        pool.parallel_run(nt, [&](const std::size_t tid, const std::size_t) {
            const auto& src = scratch.thread_edges[tid];
            if (!src.empty()) {
                std::copy(
                    src.begin(), src.end(),
                    flat_edges.begin() + static_cast<std::ptrdiff_t>(scratch.thread_offsets[tid]));
            }
        });
    };

    // Expand T shells:
    //   s = 0..T-1 are active receiver shells S_s;
    //   neighbors of S_s not yet stamped enter shell S_{s+1}.
    //   Inner shells S_1..S_{T-1} are sorted by (species, global_id) so each
    //   shell forms exact species-contiguous row groups. The outer shell S_T
    //   serves as layer-0 feature sources only.
    std::array<std::size_t, SpatialTileGraph::kMaxLayers> cumulative_shell_edges{};
    const bool device_edges = (search != nullptr) && search->keeps_edges();
    std::size_t running_edges = 0;
    for (int s = 0; s < num_layers; ++s) {
        const std::size_t us = static_cast<std::size_t>(s);
        const auto& current_shell = scratch.shell_globals[us];
        auto& current_degrees = scratch.shell_degrees[us];
        auto& current_edges = scratch.shell_edges[us];
        const std::size_t begin = device_edges ? out.neigh_indices.size() : running_edges;
        if (search != nullptr) {
            current_degrees.resize(current_shell.size());
            if (!current_shell.empty())
                search->append_shell(cell_list, current_shell, current_degrees, out);
            if (device_edges) {
                for (const int degree : current_degrees)
                    running_edges += static_cast<std::size_t>(degree);
            } else {
                running_edges = out.neigh_indices.size();
            }
        } else {
            if (!current_shell.empty())
                collect_edges_parallel(current_shell, current_degrees, current_edges);
            running_edges += current_edges.size();
        }
        const std::size_t source_end = device_edges ? out.neigh_indices.size() : running_edges;
        auto source_at = [&](const std::size_t i) -> int {
            return (search != nullptr)
                ? out.neigh_indices[i]
                : current_edges[i - begin].source_global;
        };
        cumulative_shell_edges[us] = running_edges;

        if (s + 1 < num_layers) {
            auto& next_shell = scratch.shell_globals[us + 1];
            next_shell.clear();
            for (std::size_t i = begin; i < source_end; ++i) {
                const int source = source_at(i);
                const std::size_t g = static_cast<std::size_t>(source);
                if (scratch.stamp[g] != tile_stamp) {
                    scratch.stamp[g] = tile_stamp;
                    next_shell.push_back(source);
                }
            }
            sort_by_species_then_id(next_shell);
            const int base_local = static_cast<int>(out.local_to_global.size());
            const int next_count = static_cast<int>(next_shell.size());
            for (int h = 0; h < next_count; ++h) {
                const int g = next_shell[static_cast<std::size_t>(h)];
                scratch.local_id[static_cast<std::size_t>(g)] = base_local + h;
                out.local_to_global.push_back(g);
            }
            out.shell_offsets[us + 1] = static_cast<int>(out.local_to_global.size());
        } else {
            // Outer feature shell S_T (Layer-0 sources only; no outgoing edges).
            // Sort deterministically by (species, global_id) for reproducibility.
            const std::size_t outer_begin = out.local_to_global.size();
            for (std::size_t i = begin; i < source_end; ++i) {
                const int source = source_at(i);
                const std::size_t g = static_cast<std::size_t>(source);
                if (scratch.stamp[g] != tile_stamp) {
                    scratch.stamp[g] = tile_stamp;
                    out.local_to_global.push_back(source);
                }
            }
            if (out.local_to_global.size() > outer_begin) {
                std::sort(
                    out.local_to_global.begin()
                        + static_cast<std::ptrdiff_t>(outer_begin),
                    out.local_to_global.end(),
                    [atom_types](const int left, const int right) {
                        const int lt = atom_types[static_cast<std::size_t>(left)];
                        const int rt = atom_types[static_cast<std::size_t>(right)];
                        if (lt != rt)
                            return lt < rt;
                        return left < right;
                    });
                for (std::size_t idx = outer_begin; idx < out.local_to_global.size(); ++idx) {
                    scratch.local_id[static_cast<std::size_t>(out.local_to_global[idx])] =
                        static_cast<int>(idx);
                }
            }
            out.shell_offsets[us + 1] = static_cast<int>(out.local_to_global.size());
        }
    }

    const int num_active = out.shell_offsets[static_cast<std::size_t>(num_layers - 1)];
    const int num_features = out.shell_offsets[static_cast<std::size_t>(num_layers)];
    const std::size_t total_edge_count = running_edges;
    if (total_edge_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "tile-v4 tile edge count exceeds 32-bit CSR indexing.");

    out.num_owned = num_owned;
    out.num_active = num_active;
    out.num_features = num_features;
    out.num_owned_edges = static_cast<int>(cumulative_shell_edges[0]);
    out.num_total_edges = static_cast<int>(total_edge_count);
    for (int layer = 0; layer < num_layers; ++layer) {
        const std::size_t max_shell = static_cast<std::size_t>(num_layers - 1 - layer);
        out.layer_active_nodes[static_cast<std::size_t>(layer)] =
            out.shell_offsets[max_shell];
        out.layer_edge_counts[static_cast<std::size_t>(layer)] =
            static_cast<int>(cumulative_shell_edges[max_shell]);
    }

    out.feature_types.resize(static_cast<std::size_t>(num_features));
    for (int local = 0; local < num_features; ++local)
        out.feature_types[static_cast<std::size_t>(local)] =
            atom_types[static_cast<std::size_t>(
                out.local_to_global[static_cast<std::size_t>(local)])];
    out.node_types.assign(
        out.feature_types.begin(),
        out.feature_types.begin() + static_cast<std::ptrdiff_t>(num_active));

    // Build species row groups independently per active shell so every
    // shell boundary aligns on an exact species-group boundary.
    int seg_begin = 0;
    for (int s = 0; s < num_layers; ++s) {
        const int seg_end = out.shell_offsets[static_cast<std::size_t>(s)];
        append_species_groups(
            out.node_types, seg_begin, seg_end,
            out.row_group_offsets, out.row_group_types);
        seg_begin = seg_end;
    }
    out.row_group_offsets.push_back(num_active);

    // Populate CSR degrees and offsets across all active shells.
    out.num_neigh.resize(static_cast<std::size_t>(num_active));
    int node_cursor = 0;
    for (int s = 0; s < num_layers; ++s) {
        const auto& degs = scratch.shell_degrees[static_cast<std::size_t>(s)];
        for (const int d : degs)
            out.num_neigh[static_cast<std::size_t>(node_cursor++)] = d;
    }
    out.first_neigh.resize(static_cast<std::size_t>(num_active));
    int edge_cursor = 0;
    for (int r = 0; r < num_active; ++r) {
        out.first_neigh[static_cast<std::size_t>(r)] = edge_cursor;
        edge_cursor += out.num_neigh[static_cast<std::size_t>(r)];
    }

    if (device_edges) {
        out.neigh_indices.clear();
        out.neigh_types.clear();
        out.xyz.clear();
        out.radii.clear();
        out.edge_shifts.clear();
        out.edge_receivers.clear();
        out.node_weights.clear();
        out.edge_weights.clear();
        return;
    }

    out.neigh_indices.resize(total_edge_count);
    out.neigh_types.resize(total_edge_count);
    if (search == nullptr) {
        out.xyz.resize(3 * total_edge_count);
        out.radii.resize(total_edge_count);
        if (record_shifts) {
            out.edge_shifts.resize(3 * total_edge_count);
            out.edge_receivers.resize(total_edge_count);
        }
    }

    const int* const local_id_ptr = scratch.local_id.data();
    int* const out_neigh_idx = out.neigh_indices.data();
    int* const out_neigh_type = out.neigh_types.data();
    if (search != nullptr) {
        const std::size_t nt = (total_edge_count >= 16384 && max_threads > 1) ? max_threads : 1u;
        pool.parallel_run(nt, [&](const std::size_t tid, const std::size_t active_nt) {
            const std::size_t begin = (total_edge_count * tid) / active_nt;
            const std::size_t end = (total_edge_count * (tid + 1)) / active_nt;
            for (std::size_t i = begin; i < end; ++i) {
                const int source = out_neigh_idx[i];
                out_neigh_type[i] = atom_types[static_cast<std::size_t>(source)];
                out_neigh_idx[i] = local_id_ptr[static_cast<std::size_t>(source)];
            }
        });
        out.node_weights.clear();
        out.edge_weights.clear();
        return;
    }

    double* const out_xyz = out.xyz.data();
    double* const out_radii = out.radii.data();
    int* const out_shifts = record_shifts ? out.edge_shifts.data() : nullptr;

    auto write_edges = [&](const std::vector<RawEdge>& edges, const std::size_t dst_offset) {
        const std::size_t count = edges.size();
        const RawEdge* const src_ptr = edges.data();
        const std::size_t nt = (count >= 16384 && max_threads > 1) ? max_threads : 1u;
        pool.parallel_run(nt, [&](const std::size_t tid, const std::size_t active_nt) {
            const std::size_t begin = (count * tid) / active_nt;
            const std::size_t end = (count * (tid + 1)) / active_nt;
            for (std::size_t k = begin; k < end; ++k) {
                const RawEdge& e = src_ptr[k];
                const std::size_t idx = dst_offset + k;
                const std::size_t g = static_cast<std::size_t>(e.source_global);
                out_neigh_idx[idx] = local_id_ptr[g];
                out_neigh_type[idx] = atom_types[g];
                out_xyz[3 * idx] = e.dx;
                out_xyz[3 * idx + 1] = e.dy;
                out_xyz[3 * idx + 2] = e.dz;
                out_radii[idx] = e.dist;
                if (record_shifts) {
                    out_shifts[3 * idx] = e.shift_x;
                    out_shifts[3 * idx + 1] = e.shift_y;
                    out_shifts[3 * idx + 2] = e.shift_z;
                }
            }
        });
    };
    std::size_t edge_offset = 0;
    for (int s = 0; s < num_layers; ++s) {
        const auto& edges = scratch.shell_edges[static_cast<std::size_t>(s)];
        if (!edges.empty()) {
            write_edges(edges, edge_offset);
            edge_offset += edges.size();
        }
    }

    if (record_shifts && total_edge_count > 0) {
        int* const out_rec = out.edge_receivers.data();
        for (int r = 0; r < num_active; ++r) {
            const int begin = out.first_neigh[static_cast<std::size_t>(r)];
            const int end = begin + out.num_neigh[static_cast<std::size_t>(r)];
            std::fill(out_rec + begin, out_rec + end, r);
        }
    }
    out.node_weights.clear();
    out.edge_weights.clear();
}

void expand_spatial_tile_graph_alchemical(
    const SpatialTileGraph& phys,
    const TileAlchemicalDescriptor& descriptor,
    SpatialTileGraph& out)
{
    if (!descriptor.active())
        throw std::invalid_argument(
            "expand_spatial_tile_graph_alchemical requires an active descriptor.");

    const int num_layers = phys.num_layers;
    out.num_layers = num_layers;
    out.num_owned = 0;
    out.num_active = 0;
    out.num_features = 0;
    out.num_owned_edges = 0;
    out.num_total_edges = 0;
    out.has_shifts = phys.has_shifts;
    out.shell_offsets.fill(0);
    out.layer_active_nodes.fill(0);
    out.layer_edge_counts.fill(0);
    out.local_to_global.clear();
    out.node_types.clear();
    out.feature_types.clear();
    out.row_group_offsets.clear();
    out.row_group_types.clear();
    out.num_neigh.clear();
    out.first_neigh.clear();
    out.neigh_indices.clear();
    out.neigh_types.clear();
    out.xyz.clear();
    out.radii.clear();
    out.edge_shifts.clear();
    out.edge_receivers.clear();
    out.node_weights.clear();
    out.edge_weights.clear();

    if (phys.num_features == 0 || num_layers <= 0)
        return;

    const int* const atom_offsets = descriptor.atom_virtual_offsets.data();
    const int* const virt_types = descriptor.virtual_types.data();
    const int* const virt_slots = descriptor.virtual_slots.data();
    const double* const slot_weights = descriptor.slot_weights.data();

    struct VirtualNodeEntry {
        int phys_local;
        int global_atom;
        int species;
        int slot;
        int virtual_index;
    };

    std::vector<VirtualNodeEntry> entries;
    entries.reserve(static_cast<std::size_t>(phys.num_features) * 2u);

    int shell_begin = 0;
    for (int s = 0; s <= num_layers; ++s) {
        const int shell_end = phys.shell_offsets[static_cast<std::size_t>(s)];
        const std::size_t entry_begin = entries.size();
        for (int p = shell_begin; p < shell_end; ++p) {
            const int g = phys.local_to_global[static_cast<std::size_t>(p)];
            const int v_begin = atom_offsets[static_cast<std::size_t>(g)];
            const int v_end = atom_offsets[static_cast<std::size_t>(g + 1)];
            for (int v = v_begin; v < v_end; ++v) {
                entries.push_back(VirtualNodeEntry{
                    p,
                    g,
                    virt_types[static_cast<std::size_t>(v)],
                    virt_slots[static_cast<std::size_t>(v)],
                    v,
                });
            }
        }
        std::sort(
            entries.begin() + static_cast<std::ptrdiff_t>(entry_begin),
            entries.end(),
            [](const VirtualNodeEntry& a, const VirtualNodeEntry& b) {
                if (a.species != b.species)
                    return a.species < b.species;
                if (a.global_atom != b.global_atom)
                    return a.global_atom < b.global_atom;
                return a.virtual_index < b.virtual_index;
            });
        out.shell_offsets[static_cast<std::size_t>(s)] =
            static_cast<int>(entries.size());
        shell_begin = shell_end;
    }

    const int num_owned = out.shell_offsets[0];
    const int num_active = out.shell_offsets[static_cast<std::size_t>(num_layers - 1)];
    const int num_features = out.shell_offsets[static_cast<std::size_t>(num_layers)];
    out.num_owned = num_owned;
    out.num_active = num_active;
    out.num_features = num_features;

    out.local_to_global.resize(static_cast<std::size_t>(num_features));
    out.feature_types.resize(static_cast<std::size_t>(num_features));
    out.node_types.resize(static_cast<std::size_t>(num_active));
    out.node_weights.resize(static_cast<std::size_t>(num_active));

    // Build O(1) CSR lookup from physical local node p -> its virtual copies in out.
    const std::size_t n_phys_feat = static_cast<std::size_t>(phys.num_features);
    std::vector<int> phys_virt_counts(n_phys_feat, 0);
    for (int v = 0; v < num_features; ++v) {
        const auto& e = entries[static_cast<std::size_t>(v)];
        out.local_to_global[static_cast<std::size_t>(v)] = e.global_atom;
        out.feature_types[static_cast<std::size_t>(v)] = e.species;
        if (v < num_active) {
            out.node_types[static_cast<std::size_t>(v)] = e.species;
            out.node_weights[static_cast<std::size_t>(v)] =
                (e.slot < 0) ? 1.0 : slot_weights[static_cast<std::size_t>(e.slot)];
        }
        ++phys_virt_counts[static_cast<std::size_t>(e.phys_local)];
    }
    std::vector<int> phys_virt_offsets(n_phys_feat + 1u, 0);
    for (std::size_t p = 0; p < n_phys_feat; ++p)
        phys_virt_offsets[p + 1u] = phys_virt_offsets[p] + phys_virt_counts[p];
    std::vector<int> phys_virt_cursors = phys_virt_offsets;
    std::vector<int> phys_virt_local(static_cast<std::size_t>(num_features));
    for (int v = 0; v < num_features; ++v) {
        const int p = entries[static_cast<std::size_t>(v)].phys_local;
        const int pos = phys_virt_cursors[static_cast<std::size_t>(p)]++;
        phys_virt_local[static_cast<std::size_t>(pos)] = v;
    }

    // Build species row groups independently per active shell.
    int seg_begin = 0;
    for (int s = 0; s < num_layers; ++s) {
        const int seg_end = out.shell_offsets[static_cast<std::size_t>(s)];
        append_species_groups(
            out.node_types, seg_begin, seg_end,
            out.row_group_offsets, out.row_group_types);
        seg_begin = seg_end;
    }
    out.row_group_offsets.push_back(num_active);

    // Count virtual edges per active virtual receiver first so all output
    // vectors allocate once at exact size.
    out.num_neigh.resize(static_cast<std::size_t>(num_active), 0);
    out.first_neigh.resize(static_cast<std::size_t>(num_active), 0);
    std::size_t total_edges = 0;
    std::array<std::size_t, SpatialTileGraph::kMaxLayers> cumulative_shell_edges{};
    int cur_shell = 0;
    for (int rec = 0; rec < num_active; ++rec) {
        while (cur_shell < num_layers
               && rec >= out.shell_offsets[static_cast<std::size_t>(cur_shell)]) {
            cumulative_shell_edges[static_cast<std::size_t>(cur_shell)] = total_edges;
            ++cur_shell;
        }
        const auto& rec_entry = entries[static_cast<std::size_t>(rec)];
        const int p_rec = rec_entry.phys_local;
        const int rec_slot = rec_entry.slot;
        const int pe_begin = phys.first_neigh[static_cast<std::size_t>(p_rec)];
        const int pe_end = pe_begin + phys.num_neigh[static_cast<std::size_t>(p_rec)];
        int deg = 0;
        for (int pe = pe_begin; pe < pe_end; ++pe) {
            const int p_src = phys.neigh_indices[static_cast<std::size_t>(pe)];
            const int sv_begin = phys_virt_offsets[static_cast<std::size_t>(p_src)];
            const int sv_end = phys_virt_offsets[static_cast<std::size_t>(p_src) + 1u];
            if (rec_slot < 0) {
                deg += (sv_end - sv_begin);
            } else {
                for (int sv = sv_begin; sv < sv_end; ++sv) {
                    const int out_src = phys_virt_local[static_cast<std::size_t>(sv)];
                    const int src_slot = entries[static_cast<std::size_t>(out_src)].slot;
                    if (src_slot < 0 || src_slot == rec_slot)
                        ++deg;
                }
            }
        }
        out.first_neigh[static_cast<std::size_t>(rec)] = static_cast<int>(total_edges);
        out.num_neigh[static_cast<std::size_t>(rec)] = deg;
        total_edges += static_cast<std::size_t>(deg);
    }
    while (cur_shell < num_layers) {
        cumulative_shell_edges[static_cast<std::size_t>(cur_shell)] = total_edges;
        ++cur_shell;
    }

    if (total_edges > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "tile-v4 alchemical tile edge count exceeds 32-bit CSR indexing.");

    out.num_owned_edges = static_cast<int>(cumulative_shell_edges[0]);
    out.num_total_edges = static_cast<int>(total_edges);
    for (int layer = 0; layer < num_layers; ++layer) {
        const std::size_t max_shell = static_cast<std::size_t>(num_layers - 1 - layer);
        out.layer_active_nodes[static_cast<std::size_t>(layer)] =
            out.shell_offsets[max_shell];
        out.layer_edge_counts[static_cast<std::size_t>(layer)] =
            static_cast<int>(cumulative_shell_edges[max_shell]);
    }

    out.neigh_indices.resize(total_edges);
    out.neigh_types.resize(total_edges);
    out.xyz.resize(3 * total_edges);
    out.radii.resize(total_edges);
    out.edge_weights.resize(total_edges);
    if (phys.has_shifts) {
        out.edge_shifts.resize(3 * total_edges);
        out.edge_receivers.resize(total_edges);
    }

    std::size_t edge_cursor = 0;
    for (int rec = 0; rec < num_active; ++rec) {
        const auto& rec_entry = entries[static_cast<std::size_t>(rec)];
        const int p_rec = rec_entry.phys_local;
        const int rec_slot = rec_entry.slot;
        const int pe_begin = phys.first_neigh[static_cast<std::size_t>(p_rec)];
        const int pe_end = pe_begin + phys.num_neigh[static_cast<std::size_t>(p_rec)];
        for (int pe = pe_begin; pe < pe_end; ++pe) {
            const int p_src = phys.neigh_indices[static_cast<std::size_t>(pe)];
            const double dx = phys.xyz[3 * static_cast<std::size_t>(pe)];
            const double dy = phys.xyz[3 * static_cast<std::size_t>(pe) + 1u];
            const double dz = phys.xyz[3 * static_cast<std::size_t>(pe) + 2u];
            const double r = phys.radii[static_cast<std::size_t>(pe)];
            const int sx = phys.has_shifts
                ? phys.edge_shifts[3 * static_cast<std::size_t>(pe)] : 0;
            const int sy = phys.has_shifts
                ? phys.edge_shifts[3 * static_cast<std::size_t>(pe) + 1u] : 0;
            const int sz = phys.has_shifts
                ? phys.edge_shifts[3 * static_cast<std::size_t>(pe) + 2u] : 0;

            const int sv_begin = phys_virt_offsets[static_cast<std::size_t>(p_src)];
            const int sv_end = phys_virt_offsets[static_cast<std::size_t>(p_src) + 1u];
            for (int sv = sv_begin; sv < sv_end; ++sv) {
                const int out_src = phys_virt_local[static_cast<std::size_t>(sv)];
                const auto& src_entry = entries[static_cast<std::size_t>(out_src)];
                const int src_slot = src_entry.slot;
                double ew = 1.0;
                if (rec_slot < 0) {
                    if (src_slot >= 0)
                        ew = slot_weights[static_cast<std::size_t>(src_slot)];
                } else {
                    if (src_slot >= 0 && src_slot != rec_slot)
                        continue;
                }
                out.neigh_indices[edge_cursor] = out_src;
                out.neigh_types[edge_cursor] = src_entry.species;
                out.xyz[3 * edge_cursor] = dx;
                out.xyz[3 * edge_cursor + 1u] = dy;
                out.xyz[3 * edge_cursor + 2u] = dz;
                out.radii[edge_cursor] = r;
                out.edge_weights[edge_cursor] = ew;
                if (phys.has_shifts) {
                    out.edge_shifts[3 * edge_cursor] = sx;
                    out.edge_shifts[3 * edge_cursor + 1u] = sy;
                    out.edge_shifts[3 * edge_cursor + 2u] = sz;
                    out.edge_receivers[edge_cursor] = rec;
                }
                ++edge_cursor;
            }
        }
    }
}

} // namespace symmetrix::spatial_tiles
