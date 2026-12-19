// Distributed real FFT with slab-local spline assignment and owned x pencils.
#include "particle_mesh_collective.hpp"
#include "polar_phase_timer.hpp"
#include "tools_kokkos.hpp"

#include <KokkosFFT.hpp>
#ifdef SYMMETRIX_CUFFT_RUNTIME_LOAD
#include "cufft_runtime.hpp"
#endif

#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace symmetrix::particle_mesh {
namespace {

using Index = std::int64_t;
using Execution = Kokkos::DefaultExecutionSpace;
using Range = Kokkos::RangePolicy<Execution, Kokkos::IndexType<Index>>;
using mace_polar::PhaseTimer;

MeshBlocks remote_blocks(int ranks, int me, Index extent, Index scalars)
{
    MeshBlocks result;
    Index offset = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        const MeshPartition part(rank, extent, ranks);
        const Index count = rank == me ? 0 : part.length * scalars;
        result.counts.push_back(static_cast<int>(count));
        result.offsets.push_back(static_cast<int>(offset));
        offset += count;
    }
    return result;
}

template <typename Float>
class SlabPlan final : public DistributedFft<Float> {
    using Complex = Kokkos::complex<Float>;
    using Real = Kokkos::View<Float***, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;
    using Slab = Kokkos::View<Complex***, Kokkos::LayoutRight>;
    using Pencil = Kokkos::View<Complex**, Kokkos::LayoutRight>;
    using Spectrum = Kokkos::View<Complex**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;
    using Buffer = Kokkos::View<Float*>;
    using Matrix = typename DistributedFft<Float>::Matrix;
    using ConstMatrix = typename DistributedFft<Float>::ConstMatrix;
    using Direction = KokkosFFT::Direction;
    static constexpr auto unscaled = KokkosFFT::Normalization::none;

    Execution exec_;
    MeshShape mesh_;
    std::shared_ptr<MeshCollective<Float>> comm_;
    int order_;
    Index nx_, ny_, nz_, batch_, frequencies_;
    MeshPartition x_, p_;
    MeshBlocks slab_blocks_, pencil_blocks_, halo_send_, halo_receive_;
    Real real_;
    Slab slab_;
    Pencil pencil_;
    Spectrum transformed_;
    Kokkos::View<Complex*> packed_slab_, packed_pencil_;
    Buffer overlap_;
    Kokkos::View<int*> incoming_plane_;
    KokkosFFT::Plan<Execution, Real, Slab, 2> yz_forward_;
    KokkosFFT::Plan<Execution, Slab, Real, 2> yz_inverse_;
    KokkosFFT::Plan<Execution, Pencil, Spectrum, 1> x_forward_;
    KokkosFFT::Plan<Execution, Spectrum, Pencil, 1> x_inverse_;

    ParticleStencil<Float> stencil_;
    Kokkos::View<int*> counts_, permutation_;
    Buffer outgoing_, incoming_, local_adjoints_, local_forces_;
    MeshBlocks sends_, receives_, weight_send_, weight_receive_, result_send_, result_receive_;
    Index owned_ = 0, routed_ = 0;

public:
    SlabPlan(const Execution& exec, const MeshStorage<Float>& storage, int order,
        std::shared_ptr<MeshCollective<Float>> comm)
        : exec_(exec), mesh_(*storage.shape()), comm_(std::move(comm)), order_(order),
          nx_(mesh_.extent(0)), ny_(mesh_.extent(1)), nz_(mesh_.extent(2)),
          batch_(mesh_.batch()), frequencies_(ny_ * mesh_.spectrum_extent()),
          x_(comm_->rank(), nx_, comm_->size()),
          p_(comm_->rank(), frequencies_, comm_->size()),
          slab_blocks_(remote_blocks(comm_->size(), comm_->rank(), frequencies_,
              2 * x_.length * batch_)),
          pencil_blocks_(remote_blocks(comm_->size(), comm_->rank(), nx_,
              2 * p_.length * batch_)),
          real_(storage.real_field().data(), x_.length * batch_, ny_, nz_),
          slab_("mesh_yz_slab", x_.length * batch_, ny_, mesh_.spectrum_extent()),
          pencil_("mesh_x_pencil", p_.length * batch_, nx_),
          transformed_(storage.spectrum().data(), p_.length * batch_, nx_),
          packed_slab_("mesh_slab_exchange", x_.length * batch_ * (frequencies_ - p_.length)),
          packed_pencil_("mesh_pencil_exchange", (nx_ - x_.length) * batch_ * p_.length),
          yz_forward_(exec_, real_, slab_, Direction::forward, KokkosFFT::axis_type<2>{1, 2}),
          yz_inverse_(exec_, slab_, real_, Direction::backward, KokkosFFT::axis_type<2>{1, 2}),
          x_forward_(exec_, pencil_, transformed_, Direction::forward, KokkosFFT::axis_type<1>{1}),
          x_inverse_(exec_, transformed_, pencil_, Direction::backward, KokkosFFT::axis_type<1>{1}),
          counts_("mesh_route_counts", comm_->size())
    {
        // A particle belongs to the slab containing its first spline node.
        // Its last order-1 planes can extend into one or more following slabs.
        const int me = comm_->rank(), peers = comm_->size();
        const Index plane = batch_ * ny_ * nz_;
        std::vector<int> incoming;
        halo_send_.counts.resize(peers);
        halo_send_.offsets.resize(peers);
        halo_receive_.counts.resize(peers);
        for (int src = 0; src < peers; ++src) {
            const MeshPartition slab(src, nx_, peers);
            halo_receive_.offsets.push_back(static_cast<int>(incoming.size() * plane));
            for (int j = 0; j < order - 1; ++j) {
                const Index x = (slab.first + slab.length + j) % nx_;
                const int dst = static_cast<int>(x * peers / nx_);
                if (src == me) {
                    if (!halo_send_.counts[dst])
                        halo_send_.offsets[dst] = static_cast<int>(j * plane);
                    halo_send_.counts[dst] += static_cast<int>(plane);
                }
                if (dst == me) {
                    incoming.push_back(static_cast<int>(x - x_.first));
                    halo_receive_.counts[src] += static_cast<int>(plane);
                }
            }
        }
        incoming_plane_ = Kokkos::View<int*>("mesh_incoming_plane", incoming.size());
        auto host = Kokkos::create_mirror_view(incoming_plane_);
        for (std::size_t i = 0; i < incoming.size(); ++i) host(i) = incoming[i];
        Kokkos::deep_copy(incoming_plane_, host);
        overlap_ = Buffer("mesh_overlap", incoming.size() * plane);
    }

    const MeshShape& shape() const override { return mesh_; }
    int order() const override { return order_; }

    void transform(const MeshStorage<Float>& storage, FftPlanRole role) override
    {
        PhaseTimer timer("fft");
        if (role == FftPlanRole::forward_r2c) {
            halo<true>(storage);
            KokkosFFT::execute(yz_forward_, real_, slab_, unscaled);
            {
                PhaseTimer transpose("transpose");
                permute_slab<true>();
                comm_->exchange(exec_, scalars(packed_slab_), slab_blocks_,
                    scalars(packed_pencil_), pencil_blocks_);
                permute_pencil<false>();
            }
            KokkosFFT::execute(x_forward_, pencil_, transformed_, unscaled);
        } else {
            KokkosFFT::execute(x_inverse_, transformed_, pencil_, unscaled);
            {
                PhaseTimer transpose("transpose");
                permute_pencil<true>();
                comm_->exchange(exec_, scalars(packed_pencil_), pencil_blocks_,
                    scalars(packed_slab_), slab_blocks_);
                permute_slab<false>();
            }
            KokkosFFT::execute(yz_inverse_, slab_, real_, unscaled);
            halo<false>(storage);
        }
    }

    template <bool Add>
    void halo(const MeshStorage<Float>& storage)
    {
        PhaseTimer timer("halo");
        const Index plane = ny_ * nz_ * batch_;
        const auto data = storage.real_field().data();
        auto ghost = data + plane * x_.length;
        const auto overlap = overlap_;
        const auto planes = incoming_plane_;
        if (Add)
            comm_->exchange(exec_, ghost, halo_send_, overlap.data(), halo_receive_);
        Kokkos::parallel_for("Particle-mesh overlap planes", Range(exec_, 0, overlap.size()),
            KOKKOS_LAMBDA(Index i) {
                auto& value = data[planes(i / plane) * plane + i % plane];
                if (Add) Kokkos::atomic_add(&value, overlap(i));
                else overlap(i) = value;
            });
        if (!Add)
            comm_->exchange(exec_, overlap.data(), halo_receive_, ghost, halo_send_);
    }

    // MeshCollective counts real scalars, including the real/imaginary pair
    // of each complex element. Keep aligned complex transfers in the kernels.
    static Float* scalars(const Kokkos::View<Complex*>& v)
    {
        static_assert(sizeof(Complex) == 2 * sizeof(Float));
        return reinterpret_cast<Float*>(v.data());
    }

    using Team = Kokkos::TeamPolicy<Execution>;
    using Member = typename Team::member_type;
    static constexpr int threads =
        std::is_same_v<Execution::memory_space, Kokkos::HostSpace> ? 1 : 256;

    template <bool Pack>
    void permute_slab()
    {
        // A packet is [x, lane, frequency]. The slab already has this order,
        // so only the remote frequency intervals need a contiguous row copy.
        constexpr int chunk = 1024;
        const Index rows = x_.length * batch_, stride = frequencies_;
        for (int peer = 0; peer < comm_->size(); ++peer) {
            if (peer == comm_->rank()) continue;
            const MeshPartition part(peer, frequencies_, comm_->size());
            const auto slab = slab_.data() + part.first;
            const auto packet = packed_slab_.data() + slab_blocks_.offsets[peer] / 2;
            const Index width = part.length;
            const int chunks = static_cast<int>((width + chunk - 1) / chunk);
            Kokkos::parallel_for("Particle-mesh copy slab columns",
                Team(exec_, rows * chunks, threads),
                KOKKOS_LAMBDA(const Member& team) {
                    const int block = team.league_rank();
                    const Index row = block / chunks;
                    const Index start = (block % chunks) * Index(chunk);
                    for (int j = team.team_rank(); j < chunk; j += threads) {
                        const Index col = start + j;
                        if (col >= width) break;
                        if (Pack)
                            packet[row * width + col] = slab[row * stride + col];
                        else
                            slab[row * stride + col] = packet[row * width + col];
                    }
                });
        }
    }

    template <bool Pack>
    void permute_pencil()
    {
        // One team transposes an x-by-frequency tile at fixed lane. Each
        // warp reads and writes contiguous complex values, with a padded
        // pitch to avoid shared-memory bank conflicts on the transposed read.
        constexpr int tile = 32, pitch = tile + 1;
        using Scratch = Kokkos::View<Complex*, Member::scratch_memory_space,
            Kokkos::MemoryUnmanaged>;
        const auto bytes = admitted_team_scratch_bytes<Execution>(
            "Particle-mesh pencil transpose", {Scratch::shmem_size(tile * pitch)});
        const Index nx = nx_, lanes = batch_, freq = p_.length;
        const int p_tiles = static_cast<int>((freq + tile - 1) / tile);
        for (int peer = 0; peer < comm_->size(); ++peer) {
            const MeshPartition part(peer, nx, comm_->size());
            const Index xs = part.length;
            const int x_tiles = static_cast<int>((xs + tile - 1) / tile);
            // The self block goes directly between the two FFT views. It
            // occupies no packet storage and never enters the collective.
            const bool self = peer == comm_->rank();
            const Index stride = self ? frequencies_ : freq;
            const auto slab = self ? slab_.data() + p_.first
                                   : packed_pencil_.data() + pencil_blocks_.offsets[peer] / 2;
            const auto pencil = pencil_.data() + part.first;
            auto policy = Team(exec_, lanes * x_tiles * p_tiles, threads);
            policy.set_scratch_size(0, Kokkos::PerTeam(bytes));
            Kokkos::parallel_for("Particle-mesh transpose pencil tile", policy,
                KOKKOS_LAMBDA(const Member& team) {
                    const int block = team.league_rank();
                    const Index p0 = (block % p_tiles) * Index(tile);
                    const Index x0 = (block / p_tiles % x_tiles) * Index(tile);
                    const Index lane = block / p_tiles / x_tiles;
                    Scratch tmp(team.team_scratch(0), tile * pitch);
                    const Index height = Pack ? freq : xs, width = Pack ? xs : freq;
                    const Index row = Pack ? p0 : x0, col = Pack ? x0 : p0;
                    const Index ld_in = Pack ? nx : lanes * stride;
                    const Index ld_out = Pack ? lanes * stride : nx;
                    const auto in = Pack ? pencil + lane * freq * nx : slab + lane * stride;
                    const auto out = Pack ? slab + lane * stride : pencil + lane * freq * nx;
                    for (int j = team.team_rank(); j < tile * tile; j += threads) {
                        const int r = j / tile, c = j % tile;
                        if (row + r < height && col + c < width)
                            tmp(r * pitch + c) = in[(row + r) * ld_in + col + c];
                    }
                    team.team_barrier();
                    for (int j = team.team_rank(); j < tile * tile; j += threads) {
                        const int r = j / tile, c = j % tile;
                        if (col + r < width && row + c < height)
                            out[(col + r) * ld_out + row + c] = tmp(c * pitch + r);
                    }
                });
        }
    }

    static MeshBlocks scaled(const MeshBlocks& particles, Index width)
    {
        MeshBlocks b;
        for (std::size_t i = 0; i < particles.counts.size(); ++i) {
            b.counts.push_back(detail::checked_flat_index(
                particles.counts[i] * width, "distributed PME message size"));
            b.offsets.push_back(detail::checked_flat_index(
                particles.offsets[i] * width, "distributed PME message offset"));
        }
        return b;
    }

    template <typename View>
    static void grow(View& v, Index count, const char* label)
    {
        if (v.extent(0) < static_cast<std::size_t>(count))
            v = View(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), count);
    }

    void assign(const ParticleStencil<Float>& src, Index nodes) override
    {
        PhaseTimer timer("routing");
        const auto counts = counts_;
        const auto base = src.base();
        const auto weights = src.weights();
        const auto slopes = src.slopes();
        const Index nx = nx_, ny = ny_, nz = nz_, peers = comm_->size();
        const Index elements = 3 * order_, stride = 6 + 2 * elements;
        const Index first = x_.first;
        owned_ = nodes;
        grow(permutation_, nodes, "mesh_route_indices");
        const auto perm = permutation_;
        Kokkos::deep_copy(exec_, counts, 0);
        Kokkos::parallel_for("Particle-mesh count destinations", Range(exec_, 0, nodes),
            KOKKOS_LAMBDA(Index i) {
                const Index dst = wrap_node(base(3 * i), nx) * peers / nx;
                perm(i) = Kokkos::atomic_fetch_add(&counts(dst), 1);
            });
        // Only rank counts are needed on the host for variable-size transfers.
        // The device permutation and spline data stay on the execution stream.
        auto host = Kokkos::create_mirror(counts);
        Kokkos::deep_copy(host, counts);
        sends_.counts.assign(host.data(), host.data() + peers);
        receives_.counts.resize(peers);
        comm_->exchange_counts(sends_.counts.data(), receives_.counts.data());
        sends_.offsets.resize(peers);
        receives_.offsets.resize(peers);
        Index sent = 0;
        routed_ = 0;
        for (int i = 0; i < peers; ++i) {
            sends_.offsets[i] = static_cast<int>(sent);
            receives_.offsets[i] = detail::checked_flat_index(routed_, "PME routed particles");
            sent += sends_.counts[i];
            routed_ += receives_.counts[i];
        }
        Kokkos::parallel_scan("Particle-mesh destination offsets", Range(exec_, 0, peers),
            KOKKOS_LAMBDA(Index i, int& offset, bool final) {
                const int n = counts(i);
                if (final) counts(i) = offset;
                offset += n;
            });
        const auto send_stencil = scaled(sends_, stride);
        const auto recv_stencil = scaled(receives_, stride);
        weight_send_ = scaled(sends_, batch_);
        weight_receive_ = scaled(receives_, batch_);
        result_send_ = scaled(receives_, batch_ + 3);
        result_receive_ = scaled(sends_, batch_ + 3);
        const Index width = std::max(batch_ + 3, stride);
        grow(outgoing_, width * nodes, "mesh_outgoing_rows");
        grow(incoming_, width * routed_, "mesh_incoming_rows");
        grow(local_adjoints_, batch_ * routed_, "mesh_local_adjoint");
        grow(local_forces_, 3 * routed_, "mesh_local_force");
        auto new_base = stencil_.base();
        auto new_weights = stencil_.weights();
        auto new_slopes = stencil_.slopes();
        grow(new_base, 3 * routed_, "mesh_local_offsets");
        grow(new_weights, elements * routed_, "mesh_local_weights");
        grow(new_slopes, elements * routed_, "mesh_local_slopes");
        stencil_ = ParticleStencil<Float>(new_base, new_weights, new_slopes);

        const auto from = outgoing_;
        const auto to = incoming_;
        Kokkos::parallel_for("Particle-mesh pack spline", Range(exec_, 0, nodes),
            KOKKOS_LAMBDA(Index i) {
                const Index coord[3] = {wrap_node(base(3 * i), nx),
                    wrap_node(base(3 * i + 1), ny), wrap_node(base(3 * i + 2), nz)};
                perm(i) += counts(coord[0] * peers / nx);
                const Index row = perm(i) * stride;
                // Two 16-bit limbs preserve integer coordinates even in float.
                for (int d = 0; d < 3; ++d) {
                    from(row + d) = static_cast<Float>(coord[d] & 65535);
                    from(row + 3 + d) = static_cast<Float>(coord[d] >> 16);
                }
                for (Index j = 0; j < elements; ++j) {
                    from(row + 6 + j) = weights(i * elements + j);
                    from(row + 6 + elements + j) = slopes(i * elements + j);
                }
            });
        comm_->exchange(exec_, from.data(), send_stencil, to.data(), recv_stencil);
        Kokkos::parallel_for("Particle-mesh unpack spline", Range(exec_, 0, routed_),
            KOKKOS_LAMBDA(Index i) {
                const Index row = i * stride;
                for (int d = 0; d < 3; ++d) {
                    const Index v = Index(to(row + d)) + (Index(to(row + d + 3)) << 16);
                    new_base(3 * i + d) = static_cast<int>(d ? v : v - first);
                }
                for (Index j = 0; j < elements; ++j) {
                    new_weights(i * elements + j) = to(row + 6 + j);
                    new_slopes(i * elements + j) = to(row + 6 + elements + j);
                }
            });
    }

    const ParticleStencil<Float>& stencil() const override { return stencil_; }

    ConstMatrix route(const ConstMatrix& weights) override
    {
        PhaseTimer timer("routing");
        const auto perm = permutation_;
        const auto from = outgoing_;
        const Index lanes = batch_;
        Kokkos::parallel_for("Particle-mesh route weights", Range(exec_, 0, owned_ * lanes),
            KOKKOS_LAMBDA(Index i) {
                from(perm(i / lanes) * lanes + i % lanes) = weights.data()[i];
            });
        comm_->exchange(exec_, from.data(), weight_send_, incoming_.data(), weight_receive_);
        return ConstMatrix(incoming_.data(), routed_, lanes);
    }

    Matrix adjoints() const override { return Matrix(local_adjoints_.data(), routed_, batch_); }
    Matrix forces() const override { return Matrix(local_forces_.data(), routed_, 3); }

    void restore(const Matrix& output, const Matrix& position) override
    {
        PhaseTimer timer("routing");
        const auto perm = permutation_;
        const auto from = incoming_;
        const auto to = outgoing_;
        const Index lanes = batch_, width = lanes + 3;
        const auto grad = adjoints();
        const auto force = forces();
        Kokkos::parallel_for("Particle-mesh pack interpolation", Range(exec_, 0, routed_ * width),
            KOKKOS_LAMBDA(Index i) {
                const Index r = i / width, c = i % width;
                from(i) = c < lanes ? grad(r, c) : force(r, c - lanes);
            });
        comm_->exchange(exec_, from.data(), result_send_, to.data(), result_receive_);
        Kokkos::parallel_for("Particle-mesh return interpolation", Range(exec_, 0, owned_ * width),
            KOKKOS_LAMBDA(Index i) {
                const Index r = i / width, c = i % width;
                const Float value = to(perm(r) * width + c);
                if (c < lanes) output(r, c) = value;
                else position(r, c - lanes) = value;
            });
    }
};

}  // namespace

template <typename Float>
std::unique_ptr<DistributedFft<Float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace& exec, const MeshStorage<Float>& storage, int order,
    std::shared_ptr<MeshCollective<Float>> collective)
{
    const auto mesh = *storage.shape();
    if (!collective || collective->size() < 1 || collective->rank() < 0
        || collective->rank() >= collective->size() || mesh.layout() != MeshLayout::right
        || collective->size() > mesh.extent(0)
        || collective->size() > mesh.extent(1) * mesh.spectrum_extent()) {
        throw std::invalid_argument(
            "Distributed PME requires a valid rank and nonempty x slabs and frequency pencils.");
    }
    // Check the same global bounds on every rank before any rank enters MPI.
    if (mesh.spectrum_element_count() > std::numeric_limits<int>::max() / 2) {
        throw std::overflow_error("Distributed PME mesh exceeds MPI scalar count limits.");
    }
#ifdef SYMMETRIX_CUFFT_RUNTIME_LOAD
    (void)symmetrix::cufft_runtime::api();
#endif
    return std::make_unique<SlabPlan<Float>>(exec, storage, order, std::move(collective));
}

template std::unique_ptr<DistributedFft<float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshStorage<float>&, int, std::shared_ptr<MeshCollective<float>>);
template std::unique_ptr<DistributedFft<double>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshStorage<double>&, int, std::shared_ptr<MeshCollective<double>>);

}  // namespace symmetrix::particle_mesh
