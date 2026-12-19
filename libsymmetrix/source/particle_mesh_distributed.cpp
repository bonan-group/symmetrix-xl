// Distributed, unnormalized real FFT. Assignment and interpolation use the
// existing full grid indices. Real-space owners reduce their contributions to
// x slabs, then exchange yz frequencies so each rank can transform complete
// x pencils. Only the owned frequencies are nonzero at the physics boundary.
// Thus the spectral energy and cell derivatives are rank-local partial sums.
#include "particle_mesh_collective.hpp"

#include <KokkosFFT.hpp>
#ifdef SYMMETRIX_CUFFT_RUNTIME_LOAD
#include "cufft_runtime.hpp"
#endif

#include <limits>
#include <stdexcept>
#include <utility>

namespace symmetrix::particle_mesh {
namespace {

using Index = std::int64_t;
using Execution = Kokkos::DefaultExecutionSpace;
using Range = Kokkos::RangePolicy<Execution, Kokkos::IndexType<Index>>;

// Ceil boundaries make floor(index * ranks / extent) the inverse mapping.
KOKKOS_INLINE_FUNCTION Index start(Index rank, Index extent, Index ranks)
{
    return (rank * extent + ranks - 1) / ranks;
}

struct Partition {
    Index first, length;

    Partition(Index rank, Index extent, Index ranks)
        : first(start(rank, extent, ranks)), length(start(rank + 1, extent, ranks) - first)
    {
    }
};

MeshBlocks blocks(int ranks, Index extent, Index scalars)
{
    MeshBlocks result;
    for (int rank = 0; rank < ranks; ++rank) {
        const Partition part(rank, extent, ranks);
        result.counts.push_back(static_cast<int>(part.length * scalars));
        result.offsets.push_back(static_cast<int>(part.first * scalars));
    }
    return result;
}

template <typename Float>
class SlabPlan final : public DistributedFft<Float> {
    using Complex = Kokkos::complex<Float>;
    using Real = Kokkos::View<Float***, Kokkos::LayoutRight>;
    using Slab = Kokkos::View<Complex***, Kokkos::LayoutRight>;
    using Pencil = Kokkos::View<Complex**, Kokkos::LayoutRight>;
    using Buffer = Kokkos::View<Float*>;
    using Direction = KokkosFFT::Direction;
    static constexpr auto unscaled = KokkosFFT::Normalization::none;

    Execution exec_;
    MeshShape mesh_;
    std::shared_ptr<MeshCollective<Float>> comm_;
    Index nx_, ny_, nz_, batch_, frequencies_;
    Partition x_, p_;
    MeshBlocks real_blocks_, slab_blocks_, pencil_blocks_;
    Real real_;
    Slab slab_;
    Pencil pencil_, transformed_;
    Buffer packed_real_, packed_slab_, packed_pencil_;
    typename Real::host_mirror_type host_real_;
    typename Buffer::host_mirror_type host_packed_real_, host_slab_, host_pencil_;
    KokkosFFT::Plan<Execution, Real, Slab, 2> yz_forward_;
    KokkosFFT::Plan<Execution, Slab, Real, 2> yz_inverse_;
    KokkosFFT::Plan<Execution, Pencil, Pencil, 1> x_forward_, x_inverse_;

public:
    SlabPlan(const Execution& exec, const MeshShape& mesh,
        std::shared_ptr<MeshCollective<Float>> comm)
        : exec_(exec), mesh_(mesh), comm_(std::move(comm)),
          nx_(mesh.extent(0)), ny_(mesh.extent(1)), nz_(mesh.extent(2)),
          batch_(mesh.batch()), frequencies_(ny_ * mesh.spectrum_extent()),
          x_(comm_->rank(), nx_, comm_->size()),
          p_(comm_->rank(), frequencies_, comm_->size()),
          real_blocks_(blocks(comm_->size(), nx_, batch_ * ny_ * nz_)),
          slab_blocks_(blocks(comm_->size(), frequencies_, 2 * x_.length * batch_)),
          pencil_blocks_(blocks(comm_->size(), nx_, 2 * p_.length * batch_)),
          real_("mesh_real_slab", x_.length * batch_, ny_, nz_),
          slab_("mesh_yz_slab", x_.length * batch_, ny_, mesh.spectrum_extent()),
          pencil_("mesh_x_pencil", p_.length * batch_, nx_),
          transformed_("mesh_x_spectrum", p_.length * batch_, nx_),
          packed_real_("mesh_real_exchange", mesh.real_element_count()),
          packed_slab_("mesh_slab_exchange", 2 * slab_.size()),
          packed_pencil_("mesh_pencil_exchange", 2 * pencil_.size()),
          host_real_(Kokkos::create_mirror_view(real_)),
          host_packed_real_(Kokkos::create_mirror_view(packed_real_)),
          host_slab_(Kokkos::create_mirror_view(packed_slab_)),
          host_pencil_(Kokkos::create_mirror_view(packed_pencil_)),
          yz_forward_(exec_, real_, slab_, Direction::forward, KokkosFFT::axis_type<2>{1, 2}),
          yz_inverse_(exec_, slab_, real_, Direction::backward, KokkosFFT::axis_type<2>{1, 2}),
          x_forward_(exec_, pencil_, transformed_, Direction::forward, KokkosFFT::axis_type<1>{1}),
          x_inverse_(exec_, transformed_, pencil_, Direction::backward, KokkosFFT::axis_type<1>{1})
    {
    }

    const MeshShape& shape() const override { return mesh_; }

    void transform(const MeshStorage<Float>& storage, FftPlanRole role) override
    {
        if (role == FftPlanRole::forward_r2c) {
            permute_real<true>(storage);
            Kokkos::deep_copy(exec_, host_packed_real_, packed_real_);
            exec_.fence("Particle-mesh spread ready for reduce-scatter");
            comm_->reduce_scatter_sum(host_packed_real_.data(), host_real_.data(), real_blocks_);
            Kokkos::deep_copy(exec_, real_, host_real_);
            KokkosFFT::execute(yz_forward_, real_, slab_, unscaled);
            permute_slab<true>();
            exchange(packed_slab_, host_slab_, slab_blocks_, packed_pencil_, host_pencil_,
                pencil_blocks_);
            permute_pencil<false>();
            KokkosFFT::execute(x_forward_, pencil_, transformed_, unscaled);
            Kokkos::deep_copy(exec_, storage.spectrum(), Complex(0, 0));
            permute_spectrum<true>(storage);
        } else {
            permute_spectrum<false>(storage);
            KokkosFFT::execute(x_inverse_, transformed_, pencil_, unscaled);
            permute_pencil<true>();
            exchange(packed_pencil_, host_pencil_, pencil_blocks_, packed_slab_, host_slab_,
                slab_blocks_);
            permute_slab<false>();
            KokkosFFT::execute(yz_inverse_, slab_, real_, unscaled);
            Kokkos::deep_copy(exec_, host_real_, real_);
            exec_.fence("Particle-mesh inverse slabs ready for gather");
            comm_->all_gather(host_real_.data(), host_packed_real_.data(), real_blocks_);
            Kokkos::deep_copy(exec_, packed_real_, host_packed_real_);
            permute_real<false>(storage);
        }
    }

    // Keep the methods containing device lambdas public for NVCC.
    template <bool Pack>
    void permute_real(const MeshStorage<Float>& storage)
    {
        const auto field = storage.real_field();
        const auto packed = packed_real_;
        const Index nx = nx_, batch = batch_, yz = ny_ * nz_;
        Kokkos::parallel_for("Particle-mesh assign x slabs", Range(exec_, 0, field.size()),
            KOKKOS_LAMBDA(Index i) {
                const Index x = i / yz % nx, lane = i / (yz * nx);
                const Index j = (x * batch + lane) * yz + i % yz;
                if constexpr (Pack) packed(j) = field.data()[i];
                else field.data()[i] = packed(j);
            });
    }

    template <bool Pack>
    void permute_slab()
    {
        const auto slab = slab_;
        const auto packed = packed_slab_;
        const Index rows = x_.length * batch_, frequencies = frequencies_;
        Kokkos::parallel_for("Particle-mesh pack yz frequencies", Range(exec_, 0, slab.size()),
            KOKKOS_LAMBDA(Index i) {
                const Index j = 2 * ((i % frequencies) * rows + i / frequencies);
                if constexpr (Pack) {
                    packed(j) = slab.data()[i].real();
                    packed(j + 1) = slab.data()[i].imag();
                } else {
                    slab.data()[i] = Complex(packed(j), packed(j + 1));
                }
            });
    }

    template <bool Pack>
    void permute_pencil()
    {
        const auto pencil = pencil_;
        const auto packed = packed_pencil_;
        const Index nx = nx_, batch = batch_, local = p_.length, ranks = comm_->size();
        Kokkos::parallel_for("Particle-mesh assemble x pencils", Range(exec_, 0, pencil.size()),
            KOKKOS_LAMBDA(Index i) {
                const Index x = i % nx, lane = i / nx % batch, p = i / (nx * batch);
                // Each source contributes [local frequencies, source x, lane].
                const Index owner = x * ranks / nx;
                const Index first = start(owner, nx, ranks);
                const Index length = start(owner + 1, nx, ranks) - first;
                const Index j = 2 * ((first * local + p * length + x - first) * batch + lane);
                if constexpr (Pack) {
                    packed(j) = pencil.data()[i].real();
                    packed(j + 1) = pencil.data()[i].imag();
                } else {
                    pencil.data()[i] = Complex(packed(j), packed(j + 1));
                }
            });
    }

    template <bool Publish>
    void permute_spectrum(const MeshStorage<Float>& storage)
    {
        const auto spectrum = storage.spectrum();
        const auto transformed = transformed_;
        const Index nx = nx_, batch = batch_, first = p_.first, frequencies = frequencies_;
        Kokkos::parallel_for("Particle-mesh owned spectrum", Range(exec_, 0, transformed.size()),
            KOKKOS_LAMBDA(Index i) {
                const Index x = i % nx, lane = i / nx % batch, p = first + i / (nx * batch);
                const Index j = (lane * nx + x) * frequencies + p;
                if constexpr (Publish) spectrum.data()[j] = transformed.data()[i];
                else transformed.data()[i] = spectrum.data()[j];
            });
    }

private:
    void exchange(const Buffer& from, const typename Buffer::host_mirror_type& host_from,
        const MeshBlocks& send, const Buffer& to, const typename Buffer::host_mirror_type& host_to,
        const MeshBlocks& receive)
    {
        Kokkos::deep_copy(exec_, host_from, from);
        exec_.fence("Particle-mesh transpose ready");
        comm_->transpose(host_from.data(), send, host_to.data(), receive);
        Kokkos::deep_copy(exec_, to, host_to);
    }
};

}  // namespace

template <typename Float>
std::unique_ptr<DistributedFft<Float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace& exec, const MeshShape& mesh,
    std::shared_ptr<MeshCollective<Float>> collective)
{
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
    return std::make_unique<SlabPlan<Float>>(exec, mesh, std::move(collective));
}

template std::unique_ptr<DistributedFft<float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshShape&, std::shared_ptr<MeshCollective<float>>);
template std::unique_ptr<DistributedFft<double>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshShape&, std::shared_ptr<MeshCollective<double>>);

}  // namespace symmetrix::particle_mesh
