#ifndef LMP_POLAR_MESH_MPI_HPP
#define LMP_POLAR_MESH_MPI_HPP

#include <mpi.h>
#include <stdexcept>
#include <type_traits>

#include "particle_mesh_collective.hpp"

namespace LAMMPS_NS {

#ifndef MPI_STUBS
template <typename Float>
class PolarMeshMPI final : public symmetrix::particle_mesh::MeshCollective<Float> {
    using Blocks = symmetrix::particle_mesh::MeshBlocks;

public:
    explicit PolarMeshMPI(MPI_Comm world) : world_(world)
    {
        check(MPI_Comm_rank(world_, &rank_));
        check(MPI_Comm_size(world_, &size_));
    }

    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void sum(Float* host_values, int count) override
    {
        check(MPI_Allreduce(MPI_IN_PLACE, host_values, count, type(), MPI_SUM, world_));
    }

    void sum_double(double* host_values, int count) override
    {
        check(MPI_Allreduce(MPI_IN_PLACE, host_values, count, MPI_DOUBLE, MPI_SUM, world_));
    }

    void reduce_scatter_sum(const Float* local, Float* slab, const Blocks& blocks) override
    {
        check(MPI_Reduce_scatter(local, slab, blocks.counts.data(), type(), MPI_SUM, world_));
    }

    void all_gather(const Float* slab, Float* global, const Blocks& blocks) override
    {
        check(MPI_Allgatherv(slab, blocks.counts[rank_], type(), global,
            blocks.counts.data(), blocks.offsets.data(), type(), world_));
    }

    void transpose(const Float* from, const Blocks& send, Float* to, const Blocks& recv) override
    {
        check(MPI_Alltoallv(from, send.counts.data(), send.offsets.data(), type(),
            to, recv.counts.data(), recv.offsets.data(), type(), world_));
    }

private:
    static MPI_Datatype type()
    {
        static_assert(std::is_same_v<Float, float> || std::is_same_v<Float, double>);
        return std::is_same_v<Float, float> ? MPI_FLOAT : MPI_DOUBLE;
    }

    static void check(int status)
    {
        if (status != MPI_SUCCESS) throw std::runtime_error("Polar PME MPI collective failed");
    }

    MPI_Comm world_;
    int rank_;
    int size_;
};
#endif

}  // namespace LAMMPS_NS

#endif
