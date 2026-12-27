#ifndef SYMMETRIX_MH1_HALO_PLAN_HPP
#define SYMMETRIX_MH1_HALO_PLAN_HPP

#include "comm.h"
#include "particle_mesh_collective.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

namespace LAMMPS_NS {

// One row per distinct (peer, atom) pair. LAMMPS can forward an image
// through several ranks or create multiple periodic images on this rank.
// Resolve those routes once per neighbor build, then communicate directly.
template<typename Precision>
class Mh1HaloPlan {
  using Transport = symmetrix::particle_mesh::MeshCollective<Precision>;
  using Blocks = symmetrix::particle_mesh::MeshBlocks;
  using Indices = Kokkos::View<int*>;
  using Packet = Kokkos::View<Precision*>;

  struct Peers {
    Blocks rows, scalars;
    int count = 0;

    void assign_offsets()
    {
      count = 0;
      rows.offsets.resize(rows.counts.size());
      for (std::size_t rank = 0; rank < rows.counts.size(); ++rank) {
        if (rows.counts[rank] > std::numeric_limits<int>::max() - count)
          throw std::overflow_error("MH-1 halo row count exceeds MPI capacity");
        rows.offsets[rank] = count;
        count += rows.counts[rank];
      }
    }

    std::size_t prepare(std::size_t width)
    {
      if (!width || width > std::numeric_limits<int>::max()/std::max(1,count))
        throw std::overflow_error("MH-1 halo packet exceeds MPI capacity");
      scalars.counts.resize(rows.counts.size());
      scalars.offsets.resize(rows.counts.size());
      for (std::size_t rank = 0; rank < rows.counts.size(); ++rank) {
        scalars.counts[rank] = rows.counts[rank]*width;
        scalars.offsets[rank] = rows.offsets[rank]*width;
      }
      return count*width;
    }
  };

  Peers request_, supply_;
  Indices source_index_, representative_, supply_row_;
  Packet supply_packet_, request_packet_;
  int owned_ = -1;

#ifdef KOKKOS_ENABLE_HIP
  // A nonblocking stream is required when Kokkos uses the legacy default
  // stream. The two events order packet reuse across the streams.
  struct HaloStream {
    hipStream_t stream = nullptr;
    hipEvent_t packed = nullptr, received = nullptr;
    std::optional<Kokkos::HIP> execution;
    bool wait_for_pack = true;

    static void check(hipError_t status)
    {
      if (status != hipSuccess)
        throw std::runtime_error(std::string("HIP halo stream: ")+hipGetErrorString(status));
    }

    void initialize()
    {
      check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
      check(hipEventCreateWithFlags(&packed,hipEventDisableTiming));
      check(hipEventCreateWithFlags(&received,hipEventDisableTiming));
      execution.emplace(stream);
    }

    ~HaloStream()
    {
      execution.reset();
      if (received) (void)hipEventDestroy(received);
      if (packed) (void)hipEventDestroy(packed);
      if (stream) (void)hipStreamDestroy(stream);
    }

    template<class Exchange>
    void run(hipStream_t compute, Exchange exchange, const std::function<void()>& interior)
    {
      check(hipEventRecord(packed,compute));
      // On gfx906, queuing both launches behind a pending pack lets
      // interior R1 occupy the device before RCCL can make progress.
      // Wait only for the pack event, then enqueue RCCL first. There
      // is no host wait for transfer completion or artificial delay.
      if (wait_for_pack) check(hipEventSynchronize(packed));
      check(hipStreamWaitEvent(stream,packed,0));
      exchange(*execution);
      check(hipEventRecord(received,stream));
      interior();
      check(hipStreamWaitEvent(compute,received,0));
    }
  };
  std::unique_ptr<HaloStream> halo_stream_;
  bool overlap_reverse_ = false;
#endif

  static Indices upload(const std::vector<int>& ids)
  {
    Indices result(Kokkos::view_alloc(Kokkos::WithoutInitializing,"MH1 halo map"),ids.size());
    using Host = Kokkos::View<const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>;
    if (!ids.empty()) Kokkos::deep_copy(result,Host(ids.data(),ids.size()));
    return result;
  }

#ifndef MPI_STUBS
  void rebuild(Comm* comm, MPI_Comm world, Transport& transport, int owned, int ghosts)
  {
    // Only the rank and its local index travel through the LAMMPS swaps.
    // Both are exact integers in the double-valued metadata API.
    std::vector<std::array<double,2>> keys(owned+ghosts,{-1,-1});
    std::vector<double*> rows(keys.size());
    for (int i = 0; i < owned; ++i)
      keys[i] = {static_cast<double>(comm->me),static_cast<double>(i)};
    for (std::size_t i = 0; i < keys.size(); ++i) rows[i] = keys[i].data();
    comm->forward_comm_array(2,rows.data());

    using Owner = std::pair<int,int>;
    std::vector<Owner> remote;
    for (int i = owned; i < owned+ghosts; ++i) {
      const int peer = static_cast<int>(keys[i][0]);
      const int index = static_cast<int>(keys[i][1]);
      if (peer < 0 || peer >= comm->nprocs || index < 0 || (peer == comm->me && index >= owned))
        throw std::runtime_error("MH-1 halo could not resolve ghost owner");
      if (peer != comm->me) remote.emplace_back(peer,index);
    }
    std::sort(remote.begin(),remote.end());
    remote.erase(std::unique(remote.begin(),remote.end()),remote.end());
    // Each image keeps its own edge displacement, but all images of one
    // atom share a projected feature row. Publish their net force to one
    // LAMMPS representative for Newton reverse communication.
    std::vector<int> source(keys.size()), representative(owned+remote.size());
    for (int i = 0; i < owned; ++i) source[i] = representative[i] = i;
    for (int i = owned; i < owned+ghosts; ++i) {
      const Owner key(keys[i][0],keys[i][1]);
      if (key.first == comm->me) source[i] = key.second;
      else {
        source[i] = owned+static_cast<int>(
          std::lower_bound(remote.begin(),remote.end(),key)-remote.begin());
        representative[source[i]] = i;
      }
    }
    request_.rows.counts.assign(comm->nprocs,0);
    std::vector<int> requested;
    requested.reserve(remote.size());
    for (auto [peer,index] : remote) {
      ++request_.rows.counts[peer];
      requested.push_back(index);
    }
    supply_.rows.counts.resize(comm->nprocs);
    transport.exchange_counts(request_.rows.counts.data(),supply_.rows.counts.data());
    request_.assign_offsets();
    supply_.assign_offsets();
    std::vector<int> supplied(supply_.count);
    const int status = MPI_Alltoallv(
      requested.data(),request_.rows.counts.data(),request_.rows.offsets.data(),MPI_INT,
      supplied.data(),supply_.rows.counts.data(),supply_.rows.offsets.data(),MPI_INT,world);
    if (status != MPI_SUCCESS) throw std::runtime_error("MH-1 halo owner exchange failed");
    for (int index : supplied)
      if (index < 0 || index >= owned)
        throw std::runtime_error("MH-1 halo received an invalid owner row");
    source_index_ = upload(source);
    representative_ = upload(representative);
    supply_row_ = upload(supplied);
    owned_ = owned;
  }
#endif

 public:
  void invalidate() { owned_ = -1; }

#ifdef KOKKOS_ENABLE_HIP
  void configure_overlap(std::string_view mode)
  {
    if (mode != "0" && mode != "split" && mode != "forward" && mode != "both" && mode != "queued")
      throw std::invalid_argument(
        "SYMMETRIX_HIP_H1_OVERLAP must be 0, split, forward, both or queued");
    overlap_reverse_ = mode == "both" || mode == "queued";
    halo_stream_.reset();
    if (mode == "forward" || overlap_reverse_) {
      halo_stream_ = std::make_unique<HaloStream>();
      halo_stream_->wait_for_pack = mode != "queued";
      halo_stream_->initialize();
    }
  }
#endif

  Indices source_index() const { return source_index_; }
  Indices representative() const { return representative_; }

  int prepare(Comm* comm, MPI_Comm world, Transport& transport, int owned, int ghosts,
              bool rebuild_topology)
  {
#ifdef MPI_STUBS
    throw std::logic_error("MH-1 halo preparation requires MPI");
#else
    if (owned < 0 || ghosts < 0 || ghosts > std::numeric_limits<int>::max()-owned)
      throw std::overflow_error("MH-1 halo exceeds local index capacity");
    if (owned_ < 0 || rebuild_topology) rebuild(comm,world,transport,owned,ghosts);
    if (owned_ != owned || source_index_.extent_int(0) != owned+ghosts)
      throw std::logic_error("MH-1 halo topology changed without a neighbor rebuild");
    return owned+request_.count;
#endif
  }

  template<class Rows>
  void exchange(Transport& transport, bool reverse, const Rows& rows)
  {
    if (owned_ < 0 || rows.nodes != representative_.extent(0))
      throw std::logic_error("MH-1 halo rows do not match the prepared graph");
    const auto width = rows.width;
    const auto sent = supply_.prepare(width);
    request_.prepare(width);
    if (!supply_packet_.data() || supply_packet_.extent(0) < sent)
      supply_packet_ = Packet(Kokkos::view_alloc(Kokkos::WithoutInitializing,"MH1 halo packet"),
                              std::max<std::size_t>(sent,1));
    const auto supply = supply_packet_;
    const auto owners = supply_row_;
    // Ghost rows are contiguous in peer order in both directions.
    auto* request = rows.values+owned_*width;
    const Kokkos::DefaultExecutionSpace exec;
    using Range = Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>;
    if (!reverse) {
      Kokkos::parallel_for("MH1 pack owners",Range(exec,0,sent),
        KOKKOS_LAMBDA(std::size_t i) {
          supply(i) = rows(owners(i/width),i%width);
        });
      transport.exchange(exec,supply.data(),supply_.scalars,request,request_.scalars);
    } else {
      transport.exchange(exec,request,request_.scalars,supply.data(),supply_.scalars);
      Kokkos::parallel_for("MH1 return owner adjoints",Range(exec,0,sent),
        KOKKOS_LAMBDA(std::size_t i) {
          Kokkos::atomic_add(&rows(owners(i/width),i%width),supply(i));
        });
    }
  }

  // Direct-to-slab native-precision H1 / H1-adjoint exchange for MH-0
  // foundation pipeline models (stream-ordered on `exec`, zero host staging
  // under RCCL/NCCL or GPU-aware MPI).
  template<class Evaluator>
  void exchange_foundation_h1(Transport& transport,
                              const Kokkos::DefaultExecutionSpace& exec,
                              Evaluator& mace, bool reverse,
                              [[maybe_unused]] const std::function<void()>& interior = {})
  {
    if (owned_ < 0)
      throw std::logic_error("Foundation halo plan has not been prepared");
    const std::size_t width = static_cast<std::size_t>(mace.num_LM)
      * static_cast<std::size_t>(mace.num_channels);
    const std::size_t sent = supply_.prepare(width);
    const std::size_t received = request_.prepare(width);
    if (!supply_packet_.data() || supply_packet_.extent(0) < sent)
      supply_packet_ = Packet(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "Foundation halo supply"),
        std::max<std::size_t>(sent, 1));
    if (!request_packet_.data() || request_packet_.extent(0) < received)
      request_packet_ = Packet(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "Foundation halo request"),
        std::max<std::size_t>(received, 1));
    if (!reverse && supply_.count > 0)
      mace.pack_foundation_h1_indexed_native(supply_.count, supply_row_, supply_packet_);
    if (reverse && request_.count > 0)
      mace.pack_foundation_h1_adj_range_native(owned_, request_.count, request_packet_);

    const auto transfer = [&](const Kokkos::DefaultExecutionSpace& space) {
      if (!reverse)
        transport.exchange(space, supply_packet_.data(), supply_.scalars,
                           request_packet_.data(), request_.scalars);
      else
        transport.exchange(space, request_packet_.data(), request_.scalars,
                           supply_packet_.data(), supply_.scalars);
    };
#ifdef KOKKOS_ENABLE_HIP
    if (interior && halo_stream_ && (!reverse || overlap_reverse_)) {
      halo_stream_->run(exec.hip_stream(),transfer,interior);
    } else if (interior) {
      // Same two R1 windows and packet operations, serialized control.
      transfer(exec);
      interior();
    } else
#endif
      transfer(exec);

    // The reverse receive buffer is separate from the owned adjoints.
    // Merge only once all local R1 contributions are complete.
    if (!reverse && request_.count > 0)
      mace.unpack_foundation_h1_range_native(owned_, request_.count, request_packet_);
    if (reverse && supply_.count > 0)
      mace.add_foundation_h1_adj_indexed_native(supply_.count, supply_row_, supply_packet_);
  }
};

}  // namespace LAMMPS_NS
#endif
