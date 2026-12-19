#ifndef SYMMETRIX_PARTICLE_MESH_COLLECTIVE_HPP
#define SYMMETRIX_PARTICLE_MESH_COLLECTIVE_HPP

#include "particle_mesh_storage.hpp"

#include <memory>
#include <vector>

namespace symmetrix::particle_mesh {

// The embedding program owns the communicator. All buffers are host-resident,
// and counts and displacements are in real scalars, including complex pairs.
struct MeshBlocks {
    std::vector<int> counts;
    std::vector<int> offsets;
};

template <typename Float>
struct MeshCollective {
    virtual ~MeshCollective() = default;
    [[nodiscard]] virtual int rank() const = 0;
    [[nodiscard]] virtual int size() const = 0;
    virtual void sum(Float* host_values, int count) = 0;
    virtual void sum_double(double* host_values, int count) = 0;
    virtual void reduce_scatter_sum(const Float*, Float*, const MeshBlocks&) = 0;
    virtual void all_gather(const Float*, Float*, const MeshBlocks&) = 0;
    virtual void transpose(
        const Float*, const MeshBlocks&, Float*, const MeshBlocks&) = 0;
};

template <typename Float>
struct DistributedFft {
    virtual ~DistributedFft() = default;
    [[nodiscard]] virtual const MeshShape& shape() const = 0;
    virtual void transform(const MeshStorage<Float>&, FftPlanRole) = 0;
};

template <typename Float>
std::unique_ptr<DistributedFft<Float>> build_distributed_fft(
    const Kokkos::DefaultExecutionSpace&, const MeshShape&,
    std::shared_ptr<MeshCollective<Float>>);

}  // namespace symmetrix::particle_mesh

#endif
