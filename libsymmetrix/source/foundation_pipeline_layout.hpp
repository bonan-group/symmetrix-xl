#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace symmetrix::foundation_pipeline {

inline constexpr std::string_view layout_identity = "angular-slabs-v1";

using index_type = std::size_t;
using species_id_type = std::int32_t;
using directed_edge_id_type = std::uint64_t;

namespace detail {

inline index_type checked_add(
    const index_type left,
    const index_type right,
    const std::string_view what)
{
    if (right > std::numeric_limits<index_type>::max()-left)
        throw std::overflow_error(std::string(what) + " overflow");
    return left+right;
}

inline index_type checked_mul(
    const index_type left,
    const index_type right,
    const std::string_view what)
{
    if (left != 0 && right > std::numeric_limits<index_type>::max()/left)
        throw std::overflow_error(std::string(what) + " overflow");
    return left*right;
}

inline index_type checked_bytes(
    const index_type elements,
    const index_type element_size,
    const std::string_view what)
{
    return checked_mul(elements, element_size, what);
}

inline void require_nonzero(const index_type value, const std::string_view what)
{
    if (value == 0)
        throw std::invalid_argument(std::string(what) + " must be nonzero");
}

inline void require_index(
    const index_type value,
    const index_type bound,
    const std::string_view what)
{
    if (value >= bound)
        throw std::out_of_range(std::string(what) + " is out of range");
}

inline index_type angular_components(const index_type l_max)
{
    const auto width = checked_add(l_max, 1, "angular order");
    return checked_mul(width, width, "angular component count");
}

inline index_type angular_order_count(const index_type l_max)
{
    return checked_add(l_max, 1, "angular order count");
}

inline index_type slab_prefix_components(
    const index_type l,
    const std::string_view what)
{
    return checked_mul(l, l, what);
}

inline index_type magnetic_components(
    const index_type l,
    const std::string_view what)
{
    return checked_add(checked_mul(l, 2, what), 1, what);
}

}  // namespace detail

struct AngularSlabDescriptor {
    index_type logical_nodes = 0;
    index_type node_capacity = 0;
    index_type l_max = 0;
    index_type channels = 0;

    static AngularSlabDescriptor make(
        const index_type logical_nodes_,
        const index_type node_capacity_,
        const index_type l_max_,
        const index_type channels_)
    {
        if (logical_nodes_ > node_capacity_)
            throw std::invalid_argument("logical node count exceeds node capacity");
        detail::require_nonzero(channels_, "angular slab channel count");
        static_cast<void>(detail::angular_components(l_max_));
        return {
            logical_nodes_, node_capacity_, l_max_, channels_};
    }

    index_type slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "angular slab l");
        return detail::checked_mul(
            detail::checked_mul(
                logical_nodes,
                detail::slab_prefix_components(l, "angular slab offset"),
                "angular slab offset"),
            channels,
            "angular slab offset");
    }

    index_type capacity_slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "angular capacity slab l");
        return detail::checked_mul(
            detail::checked_mul(
                node_capacity,
                detail::slab_prefix_components(
                    l, "angular capacity slab offset"),
                "angular capacity slab offset"),
            channels,
            "angular capacity slab offset");
    }

    index_type logical_elements() const
    {
        return detail::checked_mul(
            detail::checked_mul(
                logical_nodes,
                detail::angular_components(l_max),
                "angular slab logical elements"),
            channels,
            "angular slab logical elements");
    }

    index_type capacity_elements() const
    {
        return detail::checked_mul(
            detail::checked_mul(
                node_capacity,
                detail::angular_components(l_max),
                "angular slab capacity elements"),
            channels,
            "angular slab capacity elements");
    }

    index_type offset(
        const index_type l,
        const index_type node,
        const index_type m,
        const index_type channel) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "angular slab l");
        detail::require_index(node, logical_nodes, "angular slab node");
        const auto magnetic = detail::magnetic_components(
            l, "angular magnetic width");
        detail::require_index(m, magnetic, "angular slab magnetic component");
        detail::require_index(channel, channels, "angular slab channel");
        const auto row = detail::checked_add(
            detail::checked_mul(node, magnetic, "angular slab row"),
            m,
            "angular slab row");
        return detail::checked_add(
            detail::checked_add(
                slab_offset(l),
                detail::checked_mul(row, channels, "angular slab row offset"),
                "angular slab element offset"),
            channel,
            "angular slab channel offset");
    }

    index_type logical_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            logical_elements(), element_size, "angular slab logical bytes");
    }

    index_type capacity_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            capacity_elements(), element_size, "angular slab capacity bytes");
    }
};

struct Phi1SlabDescriptor {
    index_type logical_nodes = 0;
    index_type node_capacity = 0;
    index_type l_max = 0;
    index_type channels = 0;
    std::span<const index_type> paths_per_l{};

    static Phi1SlabDescriptor make(
        const index_type logical_nodes_,
        const index_type node_capacity_,
        const index_type l_max_,
        const index_type channels_,
        const std::span<const index_type> paths_per_l_)
    {
        if (logical_nodes_ > node_capacity_)
            throw std::invalid_argument("Phi1 logical node count exceeds node capacity");
        detail::require_nonzero(channels_, "Phi1 channel count");
        if (paths_per_l_.size() != detail::angular_order_count(l_max_))
            throw std::invalid_argument("Phi1 path-count length does not match l_max");
        return {
            logical_nodes_, node_capacity_, l_max_, channels_, paths_per_l_};
    }

    index_type slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi1 slab l");
        index_type offset = 0;
        for (index_type previous = 0; previous < l; ++previous) {
            const auto magnetic = detail::magnetic_components(
                previous, "Phi1 magnetic width");
            const auto rows = detail::checked_mul(
                logical_nodes, magnetic, "Phi1 slab rows");
            const auto row_paths = detail::checked_mul(
                rows, paths_per_l[previous], "Phi1 slab path rows");
            offset = detail::checked_add(
                offset,
                detail::checked_mul(
                    row_paths, channels, "Phi1 slab offset"),
                "Phi1 slab offset");
        }
        return offset;
    }

    index_type capacity_slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi1 capacity slab l");
        index_type offset = 0;
        for (index_type previous = 0; previous < l; ++previous) {
            const auto magnetic = detail::magnetic_components(
                previous, "Phi1 capacity magnetic width");
            const auto rows = detail::checked_mul(
                node_capacity, magnetic, "Phi1 capacity slab rows");
            const auto row_paths = detail::checked_mul(
                rows, paths_per_l[previous], "Phi1 capacity path rows");
            offset = detail::checked_add(
                offset,
                detail::checked_mul(
                    row_paths, channels, "Phi1 capacity slab offset"),
                "Phi1 capacity slab offset");
        }
        return offset;
    }

    index_type logical_elements() const
    {
        index_type total = 0;
        const auto l_count = detail::angular_order_count(l_max);
        for (index_type l = 0; l < l_count; ++l) {
            const auto magnetic = detail::magnetic_components(
                l, "Phi1 magnetic width");
            const auto rows = detail::checked_mul(
                logical_nodes, magnetic, "Phi1 logical slab rows");
            const auto path_rows = detail::checked_mul(
                rows, paths_per_l[l], "Phi1 logical path rows");
            total = detail::checked_add(
                total,
                detail::checked_mul(path_rows, channels, "Phi1 logical elements"),
                "Phi1 logical elements");
        }
        return total;
    }

    index_type capacity_elements() const
    {
        index_type total = 0;
        const auto l_count = detail::angular_order_count(l_max);
        for (index_type l = 0; l < l_count; ++l) {
            const auto magnetic = detail::magnetic_components(
                l, "Phi1 capacity magnetic width");
            const auto rows = detail::checked_mul(
                node_capacity, magnetic, "Phi1 capacity slab rows");
            const auto path_rows = detail::checked_mul(
                rows, paths_per_l[l], "Phi1 capacity path rows");
            total = detail::checked_add(
                total,
                detail::checked_mul(path_rows, channels, "Phi1 capacity elements"),
                "Phi1 capacity elements");
        }
        return total;
    }

    index_type offset(
        const index_type l,
        const index_type node,
        const index_type m,
        const index_type path,
        const index_type channel) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi1 slab l");
        detail::require_index(node, logical_nodes, "Phi1 slab node");
        const auto magnetic = detail::magnetic_components(
            l, "Phi1 magnetic width");
        detail::require_index(m, magnetic, "Phi1 slab magnetic component");
        detail::require_index(path, paths_per_l[l], "Phi1 slab path");
        detail::require_index(channel, channels, "Phi1 slab channel");
        const auto row = detail::checked_add(
            detail::checked_mul(node, magnetic, "Phi1 slab row"),
            m,
            "Phi1 slab row");
        const auto path_row = detail::checked_add(
            detail::checked_mul(row, paths_per_l[l], "Phi1 slab path row"),
            path,
            "Phi1 slab path row");
        return detail::checked_add(
            detail::checked_add(
                slab_offset(l),
                detail::checked_mul(
                    path_row, channels, "Phi1 slab element offset"),
                "Phi1 slab element offset"),
            channel,
            "Phi1 slab channel offset");
    }

    index_type logical_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            logical_elements(), element_size, "Phi1 slab logical bytes");
    }

    index_type capacity_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            capacity_elements(), element_size, "Phi1 slab capacity bytes");
    }
};

struct Phi0BasisDescriptor {
    index_type logical_nodes = 0;
    index_type node_capacity = 0;
    index_type l_max = 0;
    index_type active_neighbor_species = 0;
    index_type basis_width = 0;

    static Phi0BasisDescriptor make(
        const index_type logical_nodes_,
        const index_type node_capacity_,
        const index_type l_max_,
        const index_type active_neighbor_species_,
        const index_type basis_width_)
    {
        if (logical_nodes_ > node_capacity_)
            throw std::invalid_argument("Phi0 logical node count exceeds node capacity");
        detail::require_nonzero(active_neighbor_species_, "Phi0 active species count");
        detail::require_nonzero(basis_width_, "Phi0 basis width");
        static_cast<void>(detail::angular_components(l_max_));
        return {
            logical_nodes_, node_capacity_, l_max_,
            active_neighbor_species_, basis_width_};
    }

    index_type combined_columns() const
    {
        return detail::checked_mul(
            active_neighbor_species, basis_width, "Phi0 combined columns");
    }

    index_type slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi0 slab l");
        return detail::checked_mul(
            detail::checked_mul(
                logical_nodes,
                detail::slab_prefix_components(l, "Phi0 slab offset"),
                "Phi0 slab offset"),
            combined_columns(),
            "Phi0 slab offset");
    }

    index_type capacity_slab_offset(const index_type l) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi0 capacity slab l");
        return detail::checked_mul(
            detail::checked_mul(
                node_capacity,
                detail::slab_prefix_components(
                    l, "Phi0 capacity slab offset"),
                "Phi0 capacity slab offset"),
            combined_columns(),
            "Phi0 capacity slab offset");
    }

    index_type logical_elements() const
    {
        return detail::checked_mul(
            detail::checked_mul(
                logical_nodes,
                detail::angular_components(l_max),
                "Phi0 logical elements"),
            combined_columns(),
            "Phi0 logical elements");
    }

    index_type capacity_elements() const
    {
        return detail::checked_mul(
            detail::checked_mul(
                node_capacity,
                detail::angular_components(l_max),
                "Phi0 capacity elements"),
            combined_columns(),
            "Phi0 capacity elements");
    }

    index_type offset(
        const index_type l,
        const index_type node,
        const index_type m,
        const index_type neighbor_species,
        const index_type basis) const
    {
        detail::require_index(
            l, detail::angular_order_count(l_max), "Phi0 slab l");
        detail::require_index(node, logical_nodes, "Phi0 slab node");
        const auto magnetic = detail::magnetic_components(
            l, "Phi0 magnetic width");
        detail::require_index(m, magnetic, "Phi0 slab magnetic component");
        detail::require_index(
            neighbor_species, active_neighbor_species, "Phi0 neighbor species");
        detail::require_index(basis, basis_width, "Phi0 basis function");
        const auto row = detail::checked_add(
            detail::checked_mul(node, magnetic, "Phi0 slab row"),
            m,
            "Phi0 slab row");
        const auto combined = detail::checked_add(
            detail::checked_mul(
                neighbor_species, basis_width, "Phi0 combined column"),
            basis,
            "Phi0 combined column");
        return detail::checked_add(
            detail::checked_add(
                slab_offset(l),
                detail::checked_mul(row, combined_columns(), "Phi0 row offset"),
                "Phi0 element offset"),
            combined,
            "Phi0 combined column offset");
    }

    index_type logical_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            logical_elements(), element_size, "Phi0 basis logical bytes");
    }

    index_type capacity_bytes(const index_type element_size) const
    {
        return detail::checked_bytes(
            capacity_elements(), element_size, "Phi0 basis capacity bytes");
    }
};

struct SpeciesRowSegment {
    species_id_type species = 0;
    index_type begin = 0;
    index_type end = 0;
};

struct SpeciesRowPermutation {
    index_type logical_nodes = 0;
    index_type active_species_count = 0;
    std::vector<index_type> original_to_row;
    std::vector<index_type> row_to_original;
    std::vector<species_id_type> row_species;
    std::vector<index_type> species_begin;
    std::vector<index_type> species_end;

    static SpeciesRowPermutation build(
        const std::span<const species_id_type> original_species,
        const index_type active_species_count_)
    {
        if (active_species_count_ == 0 && !original_species.empty())
            throw std::invalid_argument(
                "nonempty node list requires active species");
        if (active_species_count_
            > static_cast<index_type>(
                std::numeric_limits<species_id_type>::max()))
            throw std::invalid_argument("active species count exceeds species ID range");
        SpeciesRowPermutation result;
        result.logical_nodes = original_species.size();
        result.active_species_count = active_species_count_;
        result.original_to_row.resize(result.logical_nodes);
        result.row_to_original.reserve(result.logical_nodes);
        result.row_species.reserve(result.logical_nodes);
        result.species_begin.resize(active_species_count_);
        result.species_end.resize(active_species_count_);

        index_type row = 0;
        for (index_type species = 0; species < active_species_count_; ++species) {
            result.species_begin[species] = row;
            for (index_type original = 0; original < original_species.size(); ++original) {
                const auto id = original_species[original];
                if (id < 0 || static_cast<index_type>(id) >= active_species_count_)
                    throw std::invalid_argument("node species ID is out of range");
                if (static_cast<index_type>(id) != species)
                    continue;
                result.original_to_row[original] = row;
                result.row_to_original.push_back(original);
                result.row_species.push_back(id);
                ++row;
            }
            result.species_end[species] = row;
        }
        result.validate();
        return result;
    }

    std::vector<SpeciesRowSegment> segments() const
    {
        std::vector<SpeciesRowSegment> result;
        result.reserve(active_species_count);
        for (index_type species = 0; species < active_species_count; ++species)
            result.push_back({
                static_cast<species_id_type>(species),
                species_begin[species], species_end[species]});
        return result;
    }

    void validate() const
    {
        if (original_to_row.size() != logical_nodes
            || row_to_original.size() != logical_nodes
            || row_species.size() != logical_nodes
            || species_begin.size() != active_species_count
            || species_end.size() != active_species_count)
            throw std::invalid_argument("species row permutation has inconsistent extents");
        index_type previous_end = 0;
        for (index_type species = 0; species < active_species_count; ++species) {
            if (species_begin[species] != previous_end
                || species_begin[species] > species_end[species]
                || species_end[species] > logical_nodes)
                throw std::invalid_argument("species row segments are not contiguous");
            previous_end = species_end[species];
        }
        if (previous_end != logical_nodes)
            throw std::invalid_argument("species row segments do not cover all nodes");
        for (index_type row = 0; row < logical_nodes; ++row) {
            const auto original = row_to_original[row];
            if (original >= logical_nodes || original_to_row[original] != row)
                throw std::invalid_argument("species row permutation is not inverse");
            if (row_species[row] < 0
                || static_cast<index_type>(row_species[row]) >= active_species_count)
                throw std::invalid_argument("row species ID is out of range");
        }
    }
};

struct DirectedEdgeIds {
    index_type logical_edges = 0;
    index_type edge_capacity = 0;
    std::span<const directed_edge_id_type> original_ids{};

    static DirectedEdgeIds make(
        const std::span<const directed_edge_id_type> original_ids_,
        const index_type edge_capacity_)
    {
        if (original_ids_.size() > edge_capacity_)
            throw std::invalid_argument("logical edge count exceeds edge capacity");
        return {
            original_ids_.size(), edge_capacity_, original_ids_};
    }

    directed_edge_id_type original_id(const index_type grouped_edge) const
    {
        detail::require_index(grouped_edge, logical_edges, "grouped edge");
        return original_ids[grouped_edge];
    }
};

enum class BufferLifetime {
    persistent_forward_reverse,
    forward_only,
    reverse_only,
};

struct OwnedBufferAccounting {
    std::string_view name;
    index_type element_size = 0;
    index_type logical_elements = 0;
    index_type capacity_elements = 0;
    BufferLifetime lifetime = BufferLifetime::persistent_forward_reverse;

    index_type logical_bytes() const
    {
        return detail::checked_bytes(
            logical_elements, element_size, "owned buffer logical bytes");
    }

    index_type capacity_bytes() const
    {
        return detail::checked_bytes(
            capacity_elements, element_size, "owned buffer capacity bytes");
    }
};

struct ExactBufferAlias {
    std::string_view alias_name;
    std::string_view owner_name;
    BufferLifetime lifetime = BufferLifetime::persistent_forward_reverse;
};

struct BufferAccounting {
    std::vector<OwnedBufferAccounting> owned;
    std::vector<ExactBufferAlias> exact_aliases;

    void add_owned(const OwnedBufferAccounting& buffer)
    {
        if (buffer.name.empty())
            throw std::invalid_argument("owned buffer name must not be empty");
        detail::require_nonzero(buffer.element_size, "owned buffer element size");
        if (buffer.logical_elements > buffer.capacity_elements)
            throw std::invalid_argument("owned buffer logical extent exceeds capacity");
        const auto duplicate = std::find_if(
            owned.begin(), owned.end(),
            [name = buffer.name] (const OwnedBufferAccounting& current) {
                return current.name == name;
            });
        if (duplicate != owned.end())
            throw std::invalid_argument("owned buffer name is already registered");
        const auto alias_collision = std::find_if(
            exact_aliases.begin(), exact_aliases.end(),
            [name = buffer.name] (const ExactBufferAlias& alias) {
                return alias.alias_name == name;
            });
        if (alias_collision != exact_aliases.end())
            throw std::invalid_argument("owned buffer name collides with an alias");
        owned.push_back(buffer);
    }

    void add_exact_alias(
        const std::string_view alias_name,
        const std::string_view owner_name,
        const index_type element_size,
        const index_type logical_elements,
        const index_type capacity_elements,
        const BufferLifetime lifetime)
    {
        const auto found = std::find_if(
            owned.begin(), owned.end(),
            [owner_name] (const OwnedBufferAccounting& buffer) {
                return buffer.name == owner_name;
            });
        if (found == owned.end())
            throw std::invalid_argument("buffer alias owner is not registered");
        if (found->element_size != element_size
            || found->logical_elements != logical_elements
            || found->capacity_elements != capacity_elements
            || found->lifetime != lifetime)
            throw std::invalid_argument(
                "buffer alias requires an exact extent and lifetime match");
        if (alias_name.empty())
            throw std::invalid_argument("buffer alias name must not be empty");
        const auto owner_collision = std::find_if(
            owned.begin(), owned.end(),
            [alias_name] (const OwnedBufferAccounting& buffer) {
                return buffer.name == alias_name;
            });
        if (owner_collision != owned.end())
            throw std::invalid_argument("buffer alias name collides with an owner");
        const auto alias_collision = std::find_if(
            exact_aliases.begin(), exact_aliases.end(),
            [alias_name] (const ExactBufferAlias& alias) {
                return alias.alias_name == alias_name;
            });
        if (alias_collision != exact_aliases.end())
            throw std::invalid_argument("buffer alias name is already registered");
        exact_aliases.push_back({alias_name, owner_name, lifetime});
    }

    index_type logical_bytes() const
    {
        index_type total = 0;
        for (const auto& buffer : owned)
            total = detail::checked_add(
                total, buffer.logical_bytes(), "owned logical byte accounting");
        return total;
    }

    index_type capacity_bytes() const
    {
        index_type total = 0;
        for (const auto& buffer : owned)
            total = detail::checked_add(
                total, buffer.capacity_bytes(), "owned capacity byte accounting");
        return total;
    }
};

}  // namespace symmetrix::foundation_pipeline
