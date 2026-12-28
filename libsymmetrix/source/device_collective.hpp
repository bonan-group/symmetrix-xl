#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifdef KOKKOS_ENABLE_HIP
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif

namespace symmetrix {
// Bind only the NCCL/RCCL 2 C ABI. Wheels and LAMMPS binaries built on machines
// without the NCCL/RCCL SDK can use the runtime on the deployment machine.
class DeviceCollective {
public:
    struct UniqueId { char bytes[128]; };
protected:
    struct Comm;
    using Status = int;
#ifdef KOKKOS_ENABLE_HIP
    using Stream = hipStream_t;
#else
    using Stream = cudaStream_t;
#endif
    enum DataType { i32 = 2, fp32 = 7, fp64 = 8 };
    enum Reduction { sum = 0 };

    template <typename Float>
    static constexpr DataType type()
    {
        if constexpr (std::is_same_v<Float, int>) return i32;
        return sizeof(Float) == 4 ? fp32 : fp64;
    }

    static void* open_runtime_library()
    {
#ifdef KOKKOS_ENABLE_HIP
        // Hygon DTK's librccl.so depends on librocm_smi64.so.2 in
        // .hyhal/rocm_smi/lib; preload it globally if not already visible.
        auto preload_rsmi = []() {
            if (dlopen("librocm_smi64.so.2", RTLD_NOW | RTLD_GLOBAL)) return;
            for (const char* env_name : {"ROCM_PATH", "DTK_ROOT", "DTKROOT", "HIP_PATH"}) {
                const char* root = std::getenv(env_name);
                if (!root || !*root) continue;
                const std::string p = std::string(root) + "/.hyhal/rocm_smi/lib/librocm_smi64.so.2";
                if (dlopen(p.c_str(), RTLD_NOW | RTLD_GLOBAL)) return;
            }
            (void)dlopen("/opt/dtk/.hyhal/rocm_smi/lib/librocm_smi64.so.2", RTLD_NOW | RTLD_GLOBAL);
        };
        preload_rsmi();
        for (const char* soname : {"librccl.so.1", "librccl.so"}) {
            if (void* h = dlopen(soname, RTLD_NOW | RTLD_LOCAL)) return h;
        }
        for (const char* env_name : {"ROCM_PATH", "DTK_ROOT", "DTKROOT", "HIP_PATH"}) {
            const char* root = std::getenv(env_name);
            if (!root || !*root) continue;
            for (const char* rel : {"/lib/librccl.so.1", "/lib/librccl.so"}) {
                const std::string p = std::string(root) + rel;
                if (void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
            }
        }
        if (void* h = dlopen("/opt/dtk/lib/librccl.so.1", RTLD_NOW | RTLD_LOCAL)) return h;
        return dlopen("/opt/rocm/lib/librccl.so.1", RTLD_NOW | RTLD_LOCAL);
#else
        return dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
#endif
    }

    struct Library {
        void* handle = open_runtime_library();
        template <typename T> T symbol(const char* name) const
        {
            return handle ? reinterpret_cast<T>(dlsym(handle, name)) : nullptr;
        }

        using Transfer = Status (*)(const void*, std::size_t, DataType, int, Comm*, Stream);
        using Receive = Status (*)(void*, std::size_t, DataType, int, Comm*, Stream);
        using Reduce = Status (*)(const void*, void*, std::size_t, DataType, Reduction, Comm*, Stream);

        Status (*get_id)(UniqueId*) = symbol<decltype(get_id)>("ncclGetUniqueId");
        Status (*init)(Comm**, int, UniqueId, int) = symbol<decltype(init)>("ncclCommInitRank");
        Status (*destroy)(Comm*) = symbol<decltype(destroy)>("ncclCommDestroy");
        Status (*begin)() = symbol<decltype(begin)>("ncclGroupStart");
        Status (*end)() = symbol<decltype(end)>("ncclGroupEnd");
        const char* (*error)(Status) = symbol<decltype(error)>("ncclGetErrorString");
        Transfer send = symbol<Transfer>("ncclSend");
        Receive recv = symbol<Receive>("ncclRecv");
        Reduce reduce = symbol<Reduce>("ncclAllReduce");

        bool complete() const
        {
            return get_id && init && destroy && begin && end && error && send && recv && reduce;
        }
        ~Library() { if (handle) dlclose(handle); }
    };

    static const Library& library()
    {
        static const Library api;
        return api;
    }

    Comm* comm_ = nullptr;
    void verify(Status status, const char* operation) const
    {
        if (status != 0) throw std::runtime_error(std::string(operation) + " failed: "
            + library().error(status));
    }

public:
    DeviceCollective() = default;
    DeviceCollective(const DeviceCollective&) = delete;
    DeviceCollective& operator=(const DeviceCollective&) = delete;
    ~DeviceCollective() { if (comm_) library().destroy(comm_); }

    static bool available() { return library().complete(); }


    static UniqueId unique_id()
    {
        if (!available()) throw std::runtime_error("NCCL/RCCL runtime unavailable");
        UniqueId id{};
        const auto status = library().get_id(&id);
        if (status) throw std::runtime_error(library().error(status));
        return id;
    }

    void initialize_rank(UniqueId id, int rank, int size)
    {
        if (!available()) throw std::runtime_error("NCCL/RCCL runtime unavailable");
        verify(library().init(&comm_, size, id, rank), "ncclCommInitRank");
    }

    template <typename Float>
    void all_reduce(Stream stream, Float* values, int count)
    {
        verify(library().reduce(values, values, count, type<Float>(), sum, comm_, stream),
            "ncclAllReduce");
    }

    template <typename Float, typename Blocks>
    void exchange(Stream stream, int rank, int size, const Float* from, const Blocks& send,
        Float* to, const Blocks& recv)
    {
        if (send.counts[rank] != recv.counts[rank])
            throw std::runtime_error("Symmetrix NCCL/RCCL exchange has mismatched self counts");
        if (send.counts[rank] > 0) {
#ifdef KOKKOS_ENABLE_HIP
            if (hipMemcpyAsync(to + recv.offsets[rank], from + send.offsets[rank],
                    sizeof(Float) * send.counts[rank], hipMemcpyDeviceToDevice, stream) != hipSuccess)
                throw std::runtime_error("Symmetrix RCCL self copy failed");
#else
            if (cudaMemcpyAsync(to + recv.offsets[rank], from + send.offsets[rank],
                    sizeof(Float) * send.counts[rank], cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                throw std::runtime_error("Symmetrix NCCL self copy failed");
#endif
        }

        // All peers participate in one group, including asymmetric sparse
        // halos. Always close the group before surfacing an enqueue error.
        const auto& api = library();
        verify(api.begin(), "ncclGroupStart");
        Status status = 0;
        for (int peer = 0; peer < size && status == 0; ++peer) {
            if (peer == rank) continue;
            if (send.counts[peer])
                status = api.send(from + send.offsets[peer], send.counts[peer],
                    type<Float>(), peer, comm_, stream);
            if (status == 0 && recv.counts[peer])
                status = api.recv(to + recv.offsets[peer], recv.counts[peer],
                    type<Float>(), peer, comm_, stream);
        }
        const Status end_status = api.end();
        verify(status, "ncclSend/ncclRecv");
        verify(end_status, "ncclGroupEnd");
    }
};
}  // namespace symmetrix
