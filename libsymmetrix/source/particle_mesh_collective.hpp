#ifndef SYMMETRIX_PARTICLE_MESH_COLLECTIVE_HPP
#define SYMMETRIX_PARTICLE_MESH_COLLECTIVE_HPP

#include "particle_mesh_storage.hpp"
#include "particle_mesh_stencil.hpp"

#include <memory>
#include <vector>

namespace symmetrix::particle_mesh {

// Counts and displacements are in real scalars, including complex pairs.
// The communicator and any host staging belong to the embedding program.
struct MeshBlocks {
    std::vector<int> counts;
    std::vector<int> offsets;
};

template <typename Float>
struct MeshCollective {
    using Execution = Kokkos::DefaultExecutionSpace;
    virtual ~MeshCollective() = default;
    [[nodiscard]] virtual int rank() const = 0;
    [[nodiscard]] virtual int size() const = 0;
    virtual void sum(Float* host_values, int count) = 0;
    virtual void sum_double(double* host_values, int count) = 0;
    virtual void sum_device(const Execution&, Float*, int) = 0;
    virtual void sum_double_device(const Execution&, double*, int) = 0;
    virtual void exchange_counts(const int*, int*) = 0;
    virtual void exchange(const Execution&, const Float*, const MeshBlocks&,
        Float*, const MeshBlocks&) = 0;
};

struct MeshPartition {
    using Index = std::int64_t;
    Index first, length;
    KOKKOS_INLINE_FUNCTION static Index start(Index rank, Index extent, Index ranks)
    {
        return (rank * extent + ranks - 1) / ranks;
    }
    KOKKOS_INLINE_FUNCTION MeshPartition(Index rank, Index extent, Index ranks)
        : first(start(rank, extent, ranks)),
          length(start(rank + 1, extent, ranks) - first)
    {
    }
};

template <typename Float>
struct DistributedFft {
    using Matrix = Kokkos::View<Float**, Kokkos::LayoutRight, Kokkos::MemoryUnmanaged>;
    using ConstMatrix = typename Matrix::const_type;
    virtual ~DistributedFft() = default;
    [[nodiscard]] virtual const MeshShape& shape() const = 0;
    [[nodiscard]] virtual int order() const = 0;
    virtual void transform(const MeshStorage<Float>&, FftPlanRole) = 0;
    virtual void assign(const ParticleStencil<Float>&, std::int64_t nodes) = 0;
    virtual const ParticleStencil<Float>& stencil() const = 0;
    virtual ConstMatrix route(const ConstMatrix&) = 0;
    virtual Matrix adjoints() const = 0;
    virtual Matrix forces() const = 0;
    virtual void restore(const Matrix&, const Matrix&) = 0;
};

template <typename Float>
std::unique_ptr<DistributedFft<Float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshStorage<Float>&, int,
    std::shared_ptr<MeshCollective<Float>>);

}  // namespace symmetrix::particle_mesh

#endif
