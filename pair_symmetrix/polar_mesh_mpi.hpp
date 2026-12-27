#ifndef LMP_POLAR_MESH_MPI_HPP
#define LMP_POLAR_MESH_MPI_HPP

#include "particle_mesh_collective.hpp"

#include <mpi.h>

#ifndef MPI_STUBS
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA) && __has_include(<dlfcn.h>)
#define SYMMETRIX_LMP_NCCL_RUNTIME
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#elif defined(KOKKOS_ENABLE_HIP) && __has_include(<dlfcn.h>) && __has_include(<unistd.h>)
#define SYMMETRIX_LMP_NCCL_RUNTIME
#define SYMMETRIX_LMP_RCCL_RUNTIME
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <unistd.h>
#include <cstring>
#endif

#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
#include "device_collective.hpp"
#endif

namespace LAMMPS_NS {

namespace polar_mpi {

inline void check(int status)
{
    if (status != MPI_SUCCESS) throw std::runtime_error("Symmetrix MPI collective failed");
}

enum class Transport { invalid, automatic, host, gpu, nccl };

inline Transport requested_transport()
{
    const char* value = std::getenv("SYMMETRIX_MPI_TRANSPORT");
    if (!value || std::string_view(value) == "auto") return Transport::automatic;
    if (std::string_view(value) == "host-staged-mpi") return Transport::host;
    if (std::string_view(value) == "gpu-aware-mpi") return Transport::gpu;
    if (std::string_view(value) == "nccl" || std::string_view(value) == "rccl")
        return Transport::nccl;
    return Transport::invalid;
}

inline bool gpu_aware([[maybe_unused]] bool kokkos_gpu_aware)
{
#if defined(KOKKOS_ENABLE_CUDA) && defined(MPIX_CUDA_AWARE_SUPPORT)
    return MPIX_Query_cuda_support() != 0;
#elif defined(KOKKOS_ENABLE_HIP) && defined(MPIX_ROCM_AWARE_SUPPORT)
    return MPIX_Query_rocm_support() != 0;
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    return kokkos_gpu_aware;
#else
    return false;
#endif
}

#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
class Nccl : public symmetrix::DeviceCollective {
public:
    // Device ordinals can be remapped independently on every rank. The
    // physical UUID (CUDA) or (hostname, PCI bus id) (HIP) catches two local
    // ranks sharing a single GPU/DCU.
    static bool distinct_devices(MPI_Comm world, int size)
    {
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
        int device = 0;
        if (hipGetDevice(&device) != hipSuccess)
            throw std::runtime_error("Cannot identify the current HIP device");
        using DeviceKey = std::array<char, 96>;
        DeviceKey local_key{};
        char host[64]{};
        if (gethostname(host, sizeof(host) - 1) != 0)
            std::strncpy(host, "unknown", sizeof(host) - 1);
        char bus_id[32]{};
        if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != hipSuccess)
            throw std::runtime_error("Cannot query HIP device PCI bus ID");
        std::memcpy(local_key.data(), host, 64);
        std::memcpy(local_key.data() + 64, bus_id, 32);
        std::vector<DeviceKey> ids(size);
        check(MPI_Allgather(local_key.data(), sizeof(DeviceKey), MPI_BYTE,
            ids.data(), sizeof(DeviceKey), MPI_BYTE, world));
        std::sort(ids.begin(), ids.end());
        return std::adjacent_find(ids.begin(), ids.end()) == ids.end();
#else
        int device = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, device) != cudaSuccess)
            throw std::runtime_error("Cannot identify the current CUDA device");
        using UUID = std::array<char, sizeof(prop.uuid.bytes)>;
        std::vector<UUID> ids(size);
        check(MPI_Allgather(prop.uuid.bytes, sizeof(UUID), MPI_BYTE,
            ids.data(), sizeof(UUID), MPI_BYTE, world));
        std::sort(ids.begin(), ids.end());
        return std::adjacent_find(ids.begin(), ids.end()) == ids.end();
#endif
    }

    void initialize(MPI_Comm world, int rank, int size)
    {
        UniqueId id{};
        int status = rank == 0 ? library().get_id(&id) : 0;
        check(MPI_Bcast(&status, 1, MPI_INT, 0, world));
        verify(status, "ncclGetUniqueId");
        check(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, world));
        verify(library().init(&comm_, size, id, rank), "ncclCommInitRank");
    }

};
#endif

}  // namespace polar_mpi

template <typename Float>
class PolarMeshMPI final : public symmetrix::particle_mesh::MeshCollective<Float> {
    using Blocks = symmetrix::particle_mesh::MeshBlocks;
    using Execution = Kokkos::DefaultExecutionSpace;
    using Transport = polar_mpi::Transport;
    static constexpr bool on_host =
        std::is_same_v<typename Execution::memory_space, Kokkos::HostSpace>;
    template <typename T>
    using Device = Kokkos::View<T*, typename Execution::memory_space, Kokkos::MemoryUnmanaged>;
    using Host = Kokkos::View<Float*, Kokkos::HostSpace>;

public:
    explicit PolarMeshMPI(MPI_Comm world, bool kokkos_gpu_aware = false) : world_(world)
    {
        using polar_mpi::check;
        check(MPI_Comm_rank(world_, &rank_));
        check(MPI_Comm_size(world_, &size_));
        const auto request = polar_mpi::requested_transport();
        int root_request = static_cast<int>(request);
        check(MPI_Bcast(&root_request, 1, MPI_INT, 0, world_));
        if (!unanimous(static_cast<int>(request) == root_request))
            throw std::invalid_argument("SYMMETRIX_MPI_TRANSPORT must agree on all ranks");
        if (request == Transport::invalid)
            throw std::invalid_argument(
                "SYMMETRIX_MPI_TRANSPORT must be auto, nccl, gpu-aware-mpi or host-staged-mpi");
        if (request == Transport::host) {
            reason_ = "explicit";
            return;
        }
        if (request == Transport::automatic || request == Transport::nccl) {
#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
            if (!unanimous(polar_mpi::Nccl::available()))
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
                reason_ = "librccl.so or required symbols unavailable";
#else
                reason_ = "libnccl.so.2 or required symbols unavailable";
#endif
            else if (!polar_mpi::Nccl::distinct_devices(world_, size_))
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
                reason_ = "multiple MPI ranks share a HIP device";
#else
                reason_ = "multiple MPI ranks share a CUDA device";
#endif
            else {
                nccl_.initialize(world_, rank_, size_);
                transport_ = Transport::nccl;
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
                reason_ = "distinct HIP/RCCL devices";
#else
                reason_ = "distinct CUDA devices";
#endif
                return;
            }
#else
            reason_ = on_host ? "CPU" : "NCCL unavailable on this backend";
#endif
            if (request == Transport::nccl)
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
                throw std::runtime_error(std::string("RCCL requested but unavailable: ") + reason_);
#else
                throw std::runtime_error(std::string("NCCL requested but unavailable: ") + reason_);
#endif
        }
        if (unanimous(polar_mpi::gpu_aware(kokkos_gpu_aware))) {
            transport_ = Transport::gpu;
            reason_ = "GPU-aware MPI enabled";
        } else if (request == Transport::gpu) {
            throw std::runtime_error("GPU-aware MPI requested but unavailable");
        }
    }

    const char* transport_name() const
    {
        if (transport_ == Transport::nccl) return "nccl";
        if (transport_ == Transport::gpu) return "gpu-aware-mpi";
        return "host-staged-mpi";
    }
    const char* transport_reason() const { return reason_; }
    int rank() const override { return rank_; }
    int size() const override { return size_; }

    void sum(Float* values, int count) override { reduce_host(values, count); }
    void sum_double(double* values, int count) override { reduce_host(values, count); }
    void sum_device(const Execution& exec, Float* values, int count) override
    {
        reduce(exec, values, count, graph_);
    }
    void sum_double_device(const Execution& exec, double* values, int count) override
    {
        reduce(exec, values, count, graph_double_);
    }

    void exchange_counts(const int* send, int* receive) override
    {
        polar_mpi::check(MPI_Alltoall(send, 1, MPI_INT, receive, 1, MPI_INT, world_));
    }

    void exchange(const Execution& exec, const Float* from, const Blocks& send,
        Float* to, const Blocks& recv) override
    {
#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
        if (transport_ == Transport::nccl) {
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
            nccl_.exchange(exec.hip_stream(), rank_, size_, from, send, to, recv);
#else
            nccl_.exchange(exec.cuda_stream(), rank_, size_, from, send, to, recv);
#endif
            return;
        }
#endif
        if (on_host || transport_ == Transport::gpu) {
            exec.fence("Symmetrix MPI exchange producer");
            transpose(from, send, to, recv);
            return;
        }
        // Allocate once for the largest pencil/halo so repeated steps and
        // smaller exchanges do not pay the cost of allocating host mirrors.
        const auto nsend = reserve(host_send_, send);
        const auto nrecv = reserve(host_recv_, recv);
        if (nsend)
            Kokkos::deep_copy(exec, prefix(host_send_, nsend), Device<const Float>(from, nsend));
        exec.fence("Symmetrix MPI staged send");
        transpose(host_send_.data(), send, host_recv_.data(), recv);
        if (nrecv) {
            Kokkos::deep_copy(exec, Device<Float>(to, nrecv), prefix(host_recv_, nrecv));
            exec.fence("Symmetrix MPI staged receive");
        }
    }

private:
    bool unanimous(bool local) const
    {
        int value = local;
        polar_mpi::check(MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_MIN, world_));
        return value != 0;
    }

    template <typename T>
    static MPI_Datatype type()
    {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
        return std::is_same_v<T, float> ? MPI_FLOAT : MPI_DOUBLE;
    }

    template <typename T>
    void reduce_host(T* values, int count)
    {
        polar_mpi::check(MPI_Allreduce(MPI_IN_PLACE, values, count, type<T>(), MPI_SUM, world_));
    }

    template <typename T>
    void reduce(const Execution& exec, T* values, int count, std::vector<T>& staging)
    {
#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
        if (transport_ == Transport::nccl) {
#ifdef SYMMETRIX_LMP_RCCL_RUNTIME
            nccl_.all_reduce(exec.hip_stream(), values, count);
#else
            nccl_.all_reduce(exec.cuda_stream(), values, count);
#endif
            return;
        }
#endif
        if (on_host || transport_ == Transport::gpu) {
            exec.fence("Symmetrix MPI reduction producer");
            reduce_host(values, count);
            return;
        }
        if (staging.size() < static_cast<std::size_t>(count)) staging.resize(count);
        const Device<T> data(values, count);
        const Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> host(
            staging.data(), count);
        Kokkos::deep_copy(exec, host, data);
        exec.fence("Symmetrix MPI staged reduction input");
        reduce_host(staging.data(), count);
        Kokkos::deep_copy(exec, data, host);
        exec.fence("Symmetrix MPI staged reduction output");
    }

    static auto prefix(const Host& buffer, std::size_t count)
    {
        return Kokkos::subview(buffer, std::make_pair(std::size_t(0), count));
    }

    static std::size_t reserve(Host& buffer, const Blocks& blocks)
    {
        std::size_t n = 0;
        for (std::size_t i = 0; i < blocks.counts.size(); ++i)
            if (blocks.counts[i])
                n = std::max(n, std::size_t(blocks.offsets[i]) + blocks.counts[i]);
        if (n > buffer.extent(0))
            buffer = Host(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                "Symmetrix MPI staging"), n);
        return n;
    }

    void transpose(const Float* from, const Blocks& send, Float* to, const Blocks& recv)
    {
        polar_mpi::check(MPI_Alltoallv(from, send.counts.data(), send.offsets.data(), type<Float>(),
            to, recv.counts.data(), recv.offsets.data(), type<Float>(), world_));
    }

    MPI_Comm world_;
    int rank_, size_;
    Transport transport_ = Transport::host;
    const char* reason_ = "GPU-aware MPI unavailable";
    Host host_send_, host_recv_;
    std::vector<Float> graph_;
    std::vector<double> graph_double_;
#ifdef SYMMETRIX_LMP_NCCL_RUNTIME
    polar_mpi::Nccl nccl_;
#endif
};

}  // namespace LAMMPS_NS

#undef SYMMETRIX_LMP_NCCL_RUNTIME
#undef SYMMETRIX_LMP_RCCL_RUNTIME
#endif
#endif
