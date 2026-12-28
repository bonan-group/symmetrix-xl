#pragma once

#include "device_collective.hpp"
#include "hip_halo_stream.hpp"
#include "mace_kokkos.hpp"
#include "neighbor_graph_kokkos.hpp"
#include <array>

#include <algorithm>
#include <limits>
#include <span>
#include <vector>

namespace symmetrix {

// Peer blocks are in rank order. The receiver's ghost suffix has exactly
// the same order as the corresponding subsequences of the owners' indices.
class LocalFoundationHalo {
    using Model = MACEKokkos<float>;
    struct Blocks {
        std::vector<std::size_t> counts, offsets;
        int rows = 0;

        void reset(const std::vector<int>& sizes, std::size_t width)
        {
            counts.clear();
            offsets.clear();
            rows = 0;
            for (int count : sizes) {
                if (count < 0 || count > std::numeric_limits<int>::max() - rows)
                    throw std::invalid_argument("Invalid halo row count");
                offsets.push_back(width * rows);
                counts.push_back(width * count);
                rows += count;
            }
        }
    };

    DeviceCollective collective;
    HaloStream stream;
    int rank, size, owned = 0;
    bool overlap;
    Blocks send, receive;
    Model* prepared_model = nullptr;
    Kokkos::View<int*> indices, receivers;
    Kokkos::View<double*> offsets, coordinates, xyz, radii;
    Kokkos::View<float*> supply, request;
    std::uint64_t generation = 0;

    void exchange(Model& model, bool reverse, const std::function<void()>& interior = {})
    {
        if (reverse)
            model.pack_foundation_h1_adj_range_native(owned, receive.rows, request);
        else
            model.pack_foundation_h1_indexed_native(send.rows, indices, supply);

        const auto transfer = [&](const Kokkos::HIP& exec) {
            if (reverse)
                collective.exchange(exec.hip_stream(), rank, size, request.data(),
                                    receive, supply.data(), send);
            else
                collective.exchange(exec.hip_stream(), rank, size, supply.data(),
                                    send, request.data(), receive);
        };
        if (interior)
            stream.run(model.factorized_execution_space.hip_stream(), transfer, interior);
        else
            transfer(model.factorized_execution_space);

        if (reverse)
            model.add_foundation_h1_adj_indexed_native(send.rows, indices, supply);
        else
            model.unpack_foundation_h1_range_native(owned, receive.rows, request);
    }

public:
    LocalFoundationHalo(DeviceCollective::UniqueId id, int rank_, int size_, bool overlap_)
        : rank(rank_), size(size_), overlap(overlap_)
    {
        if (rank < 0 || rank >= size) throw std::invalid_argument("Invalid RCCL rank");
        if (overlap) stream.initialize();
        collective.initialize_rank(id, rank, size);
    }

    void prepare(Model& model, int owners, const std::vector<int>& rows,
                 const std::vector<int>& outgoing, const std::vector<int>& incoming,
                 std::span<const int> targets, std::span<const double> images)
    {
        generation = 0;
        if (owners <= 0 || outgoing.size() != static_cast<std::size_t>(size)
            || incoming.size() != outgoing.size() || outgoing[rank] || incoming[rank])
            throw std::invalid_argument("Invalid local halo partition");
        const auto width = static_cast<std::size_t>(model.num_LM) * model.num_channels;
        send.reset(outgoing, width);
        receive.reset(incoming, width);
        if (rows.size() != static_cast<std::size_t>(send.rows)
            || std::any_of(rows.begin(), rows.end(), [owners](int i) {
                return i < 0 || i >= owners;
            })
            || model.execution_prepared_owned_receivers != owners
            || model.execution_prepared_node_types.extent(0)
                != static_cast<std::size_t>(owners) + receive.rows)
            throw std::invalid_argument("Halo does not match prepared graph");
        const auto edges = model.execution_prepared_neigh_indices.extent(0);
        if (targets.size() != edges || images.size() != 3 * edges
            || std::any_of(targets.begin(), targets.end(), [owners](int i) {
                return i < 0 || i >= owners;
            }))
            throw std::invalid_argument("Invalid halo edge geometry");
        model.foundation_partition_halo = overlap;
        receivers = Kokkos::View<int*>("Local receivers", edges);
        offsets = Kokkos::View<double*>("Local image offsets", 3 * edges);
        Kokkos::deep_copy(receivers,
            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                targets.data(), edges));
        Kokkos::deep_copy(offsets,
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                images.data(), images.size()));
        owned = owners;
        indices = Kokkos::View<int*>("Local halo owner indices", rows.size());
        auto host = Kokkos::create_mirror_view(indices);
        std::copy(rows.begin(), rows.end(), host.data());
        Kokkos::deep_copy(indices, host);
        allocate_workspace(model, edges, width);
    }

private:
    void allocate_workspace(Model& model, std::size_t edges, std::size_t width)
    {
        prepared_model = &model;
        coordinates = Kokkos::View<double*>("Local positions",
            3 * model.execution_prepared_node_types.extent(0));
        xyz = Kokkos::View<double*>("Local edge vectors", 3 * edges);
        radii = Kokkos::View<double*>("Local distances", edges);
        supply = Kokkos::View<float*>("Local halo supply", width * send.rows);
        request = Kokkos::View<float*>("Local halo request", width * receive.rows);
        generation = model.factorized_prepared_graph_generation;
    }

public:
    struct Domain {
        int owners;
        std::size_t edges;
        std::vector<int> local;
    };

    Domain prepare_domain(Model& model, std::span<const double> positions,
            std::span<const int> types, std::span<const double> cell,
            std::span<const double> inverse, double cutoff, std::array<int, 3> grid)
    {
        generation = 0;
        if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0
            || grid[0] > size/grid[1]/grid[2] || grid[0]*grid[1]*grid[2] != size
            || types.empty() || types.size() != positions.size()/3)
            throw std::invalid_argument("Invalid domain grid or atom arrays");
        auto graph = execution::build_periodic_neighbor_graph_kokkos(
            positions, cell, inverse, cutoff, true, [](auto& g) {
                g.sources = decltype(g.sources)(Kokkos::view_alloc(
                    Kokkos::WithoutInitializing, "Domain sources"), g.num_edges);
                g.shifts = decltype(g.shifts)(Kokkos::view_alloc(
                    Kokkos::WithoutInitializing, "Domain shifts"), g.num_edges);
            }, {rank, grid[0], grid[1], grid[2]});

        using Ints = Kokkos::View<int*>;
        const int n = graph.num_nodes;
        const int edges = static_cast<int>(graph.num_edges);
        const auto owners = graph.owners, sources = graph.sources;
        Ints used("Domain sources in use", n), ids("Domain rows", n);
        Ints local("Domain global IDs", n);
        Kokkos::parallel_for("Mark domain sources", edges, KOKKOS_LAMBDA(int e) {
            Kokkos::atomic_exchange(&used(sources(e)), 1);
        });

        // Stable scans keep owned rows in CSR order, then append one row per
        // remote atom grouped by peer. Image multiplicity stays in the edges.
        const auto compact = [&](int peer, int start, bool all) {
            int count = 0;
            Kokkos::parallel_scan("Compact domain rows", n,
                KOKKOS_LAMBDA(int i, int& offset, bool final) {
                    if (owners(i) == peer && (all || used(i))) {
                        if (final) {
                            local(start + offset) = i;
                            ids(i) = start + offset;
                        }
                        ++offset;
                    }
                }, count);
            return count;
        };
        owned = compact(rank, 0, true);
        int nodes = owned;
        std::vector<int> incoming(size);
        for (int peer = 0; peer < size; ++peer) {
            if (peer == rank) continue;
            incoming[peer] = compact(peer, nodes, false);
            nodes += incoming[peer];
        }

        // Transpose ghost requests directly between devices. Exchanging the
        // actual IDs also handles asymmetric directed lists at cutoff ties.
        const Kokkos::HIP exec;
        Blocks one;
        one.reset(std::vector<int>(size, 1), 1);
        Ints counts("Request counts", size), replies("Supply counts", size);
        auto host = Kokkos::create_mirror_view(counts);
        std::copy(incoming.begin(), incoming.end(), host.data());
        Kokkos::deep_copy(counts, host);
        collective.exchange(exec.hip_stream(), rank, size, counts.data(), one,
                            replies.data(), one);
        Kokkos::deep_copy(host, replies);
        std::vector<int> outgoing(host.data(), host.data() + size);
        receive.reset(incoming, 1);
        send.reset(outgoing, 1);
        indices = Ints("Domain supply rows", send.rows);
        collective.exchange(exec.hip_stream(), rank, size, local.data() + owned,
                            receive, indices.data(), send);
        const auto rows = indices;
        Kokkos::parallel_for("Map requested global IDs", send.rows, KOKKOS_LAMBDA(int i) {
            rows(i) = ids(rows(i));
        });
        Domain result{owned, graph.num_edges, std::vector<int>(nodes)};
        const auto compact_ids = Kokkos::subview(local, Kokkos::make_pair(0, nodes));
        Kokkos::deep_copy(Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            result.local.data(), nodes), compact_ids);
        if (!owned) return result;

        Ints global_types("Global atom types", n), features("Domain types", nodes);
        Ints degrees("Domain degrees", nodes), neighbor_types("Domain edge types", edges);
        Kokkos::deep_copy(global_types,
            Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                types.data(), n));
        const auto global_counts = graph.num_neigh;
        Kokkos::parallel_for("Gather domain atoms", nodes, KOKKOS_LAMBDA(int i) {
            features(i) = global_types(local(i));
            degrees(i) = global_counts(local(i));
        });
        const auto shifts = graph.shifts;
        Kokkos::Array<double, 9> lattice;
        std::copy(cell.begin(), cell.end(), lattice.data());
        offsets = Kokkos::View<double*>("Domain image offsets", 3*graph.num_edges);
        const auto images = offsets;
        Kokkos::parallel_for("Localize domain edges", edges, KOKKOS_LAMBDA(int e) {
            const int source = sources(e);
            neighbor_types(e) = global_types(source);
            sources(e) = ids(source);
            for (int k = 0; k < 3; ++k)
                images(3*static_cast<std::size_t>(e)+k) =
                    shifts(e,0)*lattice[k] + shifts(e,1)*lattice[3+k]
                    + shifts(e,2)*lattice[6+k];
        });
        exec.fence("Publish domain graph to evaluator");
        model.foundation_partition_halo = overlap;
        model.prepare_factorized_graph_device(nodes, nodes, features, degrees,
                                              sources, neighbor_types, owned);
        receivers = model.execution_edge_receivers;
        const auto width = static_cast<std::size_t>(model.num_LM) * model.num_channels;
        send.reset(outgoing, width);
        receive.reset(incoming, width);
        allocate_workspace(model, graph.num_edges, width);
        return result;
    }

    void run(Model& model, std::span<const double> positions)
    {
        if (&model != prepared_model || !generation
            || generation != model.factorized_prepared_graph_generation
            || positions.size() != coordinates.extent(0))
            throw std::invalid_argument("Stale partition or inconsistent coordinates");
        const auto exec = model.factorized_execution_space;
        Kokkos::deep_copy(exec, coordinates,
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                positions.data(), positions.size()));
        const auto x = coordinates, shifts = offsets, vectors = xyz, distances = radii;
        const auto src = model.execution_prepared_neigh_indices, dst = receivers;
        Kokkos::parallel_for("Local halo geometry",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(
                exec, 0, distances.extent(0)),
            KOKKOS_LAMBDA(std::size_t edge) {
                const auto i = static_cast<std::size_t>(dst(edge));
                const auto j = static_cast<std::size_t>(src(edge));
                double squared = 0;
                for (int k = 0; k < 3; ++k) {
                    const double d = x(3*j+k) - x(3*i+k) + shifts(3*edge+k);
                    vectors(3*edge+k) = d;
                    squared += d*d;
                }
                distances(edge) = Kokkos::sqrt(squared);
            });
        model.begin_foundation_distributed_evaluation(xyz, radii, generation);
        if (overlap && model.foundation_interior_rows > 0
            && model.foundation_interior_rows < owned) {
            model.foundation_halo_exchange = [&](bool reverse, const auto& interior) {
                exchange(model, reverse, interior);
            };
            try {
                model.continue_foundation_distributed_evaluation_in_place();
            } catch (...) {
                model.foundation_halo_exchange = {};
                throw;
            }
            model.foundation_halo_exchange = {};
        } else {
            exchange(model, false);
            model.continue_foundation_distributed_evaluation_in_place();
            exchange(model, true);
        }
    }
};

}  // namespace symmetrix
