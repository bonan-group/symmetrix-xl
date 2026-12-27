#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace symmetrix::execution {

// One directed CSR graph, with each receiver row owned by exactly one rank.
// Keep only atom and peer metadata until the driver allocates the final buffers.
class CpuDomainPlan {
public:
    struct Rank {
        std::vector<int> local, incoming, outgoing, supply;
        std::size_t owned = 0;
        std::size_t edges = 0;
    };

    CpuDomainPlan(int size, std::span<const int> owners,
                  std::span<const int> offsets, std::span<const int> sources)
    {
        constexpr auto limit = std::numeric_limits<int>::max();
        const auto n = owners.size();
        if (size <= 0 || n >= limit || sources.size() > limit
            || offsets.size() != n + 1 || offsets.front() != 0
            || offsets.back() != static_cast<int>(sources.size())
            || !std::is_sorted(offsets.begin(), offsets.end()))
            throw std::invalid_argument("Invalid domain count or CSR offsets");
        offsets_.assign(offsets.begin(), offsets.end());
        ranks_.resize(size);
        for (std::size_t atom = 0; atom < n; ++atom) {
            const int owner = owners[atom];
            if (owner < 0 || owner >= size)
                throw std::invalid_argument("Invalid domain owner");
            ranks_[owner].local.push_back(static_cast<int>(atom));
        }
        for (auto& rank : ranks_) {
            rank.owned = rank.local.size();
            rank.incoming.resize(size);
            rank.outgoing.resize(size);
        }

        // A generation stamp deduplicates source images without clearing a
        // global bitmap per rank. Enumerating peer rows in order yields both
        // sides of the exchange in matching order, without a ghost sort.
        std::vector<int> seen(n, -1);
        for (int r = 0; r < size; ++r) {
            auto& rank = ranks_[r];
            for (int atom : rank.local) {
                const std::size_t end = offsets_[atom + 1];
                rank.edges += end - offsets_[atom];
                for (std::size_t e = offsets_[atom]; e < end; ++e) {
                    const auto src = static_cast<std::size_t>(sources[e]);
                    if (src >= n)
                        throw std::invalid_argument("Invalid global neighbor index");
                    seen[src] = r;
                }
            }
            for (int peer = 0; peer < size; ++peer) {
                if (peer == r) continue;
                auto& owner = ranks_[peer];
                for (std::size_t row = 0; row < owner.owned; ++row) {
                    const int atom = owner.local[row];
                    if (seen[atom] != r) continue;
                    rank.local.push_back(atom);
                    owner.supply.push_back(static_cast<int>(row));
                    ++rank.incoming[peer];
                    ++owner.outgoing[r];
                }
            }
        }
    }

    const Rank& rank(std::size_t r) const { return ranks_.at(r); }

    void write_edges(std::size_t r, std::span<const int> sources,
                     std::span<const int> shifts, std::span<int> receivers,
                     std::span<int> local_sources, std::span<int> local_shifts) const
    {
        const auto& plan = rank(r);
        if (sources.size() != static_cast<std::size_t>(offsets_.back())
            || shifts.size() != 3 * sources.size()
            || receivers.size() != plan.edges || local_sources.size() != plan.edges
            || local_shifts.size() != 3 * plan.edges)
            throw std::invalid_argument("Inconsistent domain edge buffers");
        std::vector<int> ids(offsets_.size() - 1, -1);
        for (std::size_t row = 0; row < plan.local.size(); ++row)
            ids[plan.local[row]] = static_cast<int>(row);

        std::size_t dst = 0;
        for (std::size_t row = 0; row < plan.owned; ++row) {
            const int atom = plan.local[row];
            const std::size_t first = offsets_[atom], end = offsets_[atom + 1];
            if (first == end) continue;
            std::memmove(local_shifts.data() + 3 * dst, shifts.data() + 3 * first,
                         3 * (end - first) * sizeof(int));
            for (std::size_t e = first; e < end; ++e, ++dst) {
                const auto src = static_cast<std::size_t>(sources[e]);
                if (src >= ids.size() || ids[src] < 0)
                    throw std::invalid_argument("Source missing from domain plan");
                receivers[dst] = static_cast<int>(row);
                local_sources[dst] = ids[src];
            }
        }
    }

private:
    std::vector<int> offsets_;
    std::vector<Rank> ranks_;
};

} // namespace symmetrix::execution
