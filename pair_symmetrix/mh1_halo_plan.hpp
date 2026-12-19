#ifndef SYMMETRIX_MH1_HALO_PLAN_HPP
#define SYMMETRIX_MH1_HALO_PLAN_HPP

#include "comm.h"
#include "particle_mesh_collective.hpp"

#include <algorithm>
#include <array>
#include <limits>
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
    Packet packet;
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
      const auto size = count*width;
      if (!packet.data() || packet.extent(0) < size)
        packet = Packet(Kokkos::view_alloc(Kokkos::WithoutInitializing,"MH1 halo packet"),
                        std::max<std::size_t>(size,1));
      return size;
    }
  };

  Peers request_, supply_;
  Indices ghost_slot_, supply_row_;
  int owned_ = -1;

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
    std::vector<int> slots(ghosts);
    for (int i = 0; i < ghosts; ++i) {
      const Owner key(keys[owned+i][0],keys[owned+i][1]);
      // Negative slots encode periodic copies of local rows.
      slots[i] = key.first == comm->me ? -1-key.second :
        static_cast<int>(std::lower_bound(remote.begin(),remote.end(),key)-remote.begin());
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
    ghost_slot_ = upload(slots);
    supply_row_ = upload(supplied);
    owned_ = owned;
  }
#endif

 public:
  void invalidate() { owned_ = -1; }

  template<class Rows>
  void exchange(Comm* comm, MPI_Comm world, Transport& transport, int owned, int ghosts,
                bool reverse, const Rows& rows)
  {
#ifdef MPI_STUBS
    throw std::logic_error("MH-1 halo exchange requires MPI");
#else
    if (owned_ < 0) rebuild(comm,world,transport,owned,ghosts);
    if (owned_ != owned || ghost_slot_.extent(0) != ghosts || rows.nodes != owned+ghosts)
      throw std::logic_error("MH-1 halo topology changed without a neighbor rebuild");
    const auto width = rows.width;
    const auto sent = supply_.prepare(width);
    const auto received = request_.prepare(width);
    const auto supply = supply_.packet;
    const auto request = request_.packet;
    const auto owners = supply_row_;
    const auto slots = ghost_slot_;
    const Kokkos::DefaultExecutionSpace exec;
    using Range = Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>;
    if (!reverse) {
      Kokkos::parallel_for("MH1 pack owners",Range(exec,0,sent),
        KOKKOS_LAMBDA(std::size_t i) {
          supply(i) = rows(owners(i/width),i%width);
        });
      transport.exchange(exec,supply.data(),supply_.scalars,request.data(),request_.scalars);
      Kokkos::parallel_for("MH1 scatter ghosts",Range(exec,0,ghosts*width),
        KOKKOS_LAMBDA(std::size_t i) {
          const int slot = slots(i/width);
          const auto c = i%width;
          rows(owned+i/width,c) = slot < 0 ? rows(-1-slot,c) : request(slot*width+c);
        });
    } else {
      // Transpose the forward map, summing all images before sending.
      Kokkos::deep_copy(exec,Kokkos::subview(request,std::make_pair(std::size_t{0},received)),
                        Precision(0));
      Kokkos::parallel_for("MH1 sum ghost adjoints",Range(exec,0,ghosts*width),
        KOKKOS_LAMBDA(std::size_t i) {
          const int slot = slots(i/width);
          const auto c = i%width;
          auto& value = rows(owned+i/width,c);
          auto& target = slot < 0 ? rows(-1-slot,c) : request(slot*width+c);
          Kokkos::atomic_add(&target,value);
          value = Precision(0);
        });
      transport.exchange(exec,request.data(),request_.scalars,supply.data(),supply_.scalars);
      Kokkos::parallel_for("MH1 return owner adjoints",Range(exec,0,sent),
        KOKKOS_LAMBDA(std::size_t i) {
          Kokkos::atomic_add(&rows(owners(i/width),i%width),supply(i));
        });
    }
#endif
  }
};

}  // namespace LAMMPS_NS
#endif
