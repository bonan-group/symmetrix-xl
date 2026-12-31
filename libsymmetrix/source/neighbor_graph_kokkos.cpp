#include "neighbor_graph_kokkos.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <vector>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace symmetrix::execution {
namespace {

KOKKOS_INLINE_FUNCTION
int floor_div(const int numerator, const int denominator)
{
    const int quotient = numerator/denominator;
    const int remainder = numerator%denominator;
    return quotient-((remainder != 0 && remainder < 0) ? 1 : 0);
}

KOKKOS_INLINE_FUNCTION
int flatten_bin(
    const int x, const int y, const int z,
    const int nx, const int ny)
{
    const std::size_t flattened =
        (static_cast<std::size_t>(z)*static_cast<std::size_t>(ny)
            +static_cast<std::size_t>(y))*static_cast<std::size_t>(nx)
        +static_cast<std::size_t>(x);
    return static_cast<int>(flattened);
}

struct CellGrid {
    int bins[3];
    int reach[3];
    int offset;
};

} // namespace

KokkosNeighborGraph build_periodic_neighbor_graph_kokkos(
    const std::span<const double> positions,
    const std::span<const double> cell,
    const std::span<const double> inverse_cell,
    const double cutoff,
    const bool retain_shifts,
    const KokkosNeighborGraphOutputFactory& output_factory,
    const ReceiverDomain domain,
    const std::span<const int> atom_offsets,
    const std::span<const int> periodic)
{
    const bool segmented = !atom_offsets.empty();
    const std::size_t systems = segmented ? atom_offsets.size()-1 : 1;
    if (positions.size()%3 != 0 || systems == 0
        || cell.size() != 9*systems || inverse_cell.size() != cell.size()
        || (segmented && (periodic.size() != 3*systems || domain.rank >= 0))
        || (!segmented && !periodic.empty()))
        throw std::invalid_argument(
            "Kokkos neighbor graph input extents are inconsistent.");
    if (!std::isfinite(cutoff) || !(cutoff > 0.0))
        throw std::invalid_argument(
            "Kokkos neighbor graph cutoff must be finite and positive.");
    if (positions.size()/3
            >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "Kokkos neighbor graph exceeds 32-bit node indexing.");
    for (const double value : positions)
        if (!std::isfinite(value))
            throw std::invalid_argument(
                "Kokkos neighbor graph positions must be finite.");
    for (const double value : cell)
        if (!std::isfinite(value))
            throw std::invalid_argument(
                "Kokkos neighbor graph cell must be finite.");
    for (const double value : inverse_cell)
        if (!std::isfinite(value))
            throw std::invalid_argument(
                "Kokkos neighbor graph inverse cell must be finite.");
    const int num_nodes = static_cast<int>(positions.size()/3);
    if (segmented && (atom_offsets.front() != 0 || atom_offsets.back() != num_nodes
        || !std::is_sorted(atom_offsets.begin(), atom_offsets.end())))
        throw std::invalid_argument("Invalid Kokkos neighbor graph atom offsets.");

    std::vector<CellGrid> grids(systems);
    int num_bins = 0;
    constexpr int limit = std::numeric_limits<int>::max();
    for (std::size_t system=0; system<systems; ++system) {
        const auto lattice = cell.subspan(9*system, 9);
        const auto inverse = inverse_cell.subspan(9*system, 9);
        auto& grid = grids[system];
        grid.offset = num_bins;
        int count = 1;
        for (int axis=0; axis<3; ++axis) {
            double norm_squared = 0.0;
            for (int column=0; column<3; ++column) {
                double product = 0.0;
                for (int inner=0; inner<3; ++inner)
                    product += lattice[3*axis+inner]*inverse[3*inner+column];
                if (!(std::abs(product-(axis == column ? 1.0 : 0.0)) <= 1e-9))
                    throw std::invalid_argument(
                        "Kokkos neighbor graph cell and inverse cell are inconsistent.");
                const double value = inverse[3*column+axis];
                norm_squared += value*value;
            }
            // An open direction has one bin and no periodic images.
            if (segmented && !periodic[3*system+axis]) {
                grid.bins[axis] = 1;
                grid.reach[axis] = 0;
                continue;
            }
            const double norm = std::sqrt(norm_squared);
            const double bins = std::floor((1.0/norm)/cutoff);
            if (!(bins < limit))
                throw std::length_error("Kokkos neighbor graph bin extent exceeds 32-bit indexing.");
            grid.bins[axis] = std::max(1, static_cast<int>(bins));
            // Bins d apart have a minimum fractional separation of
            // (d-1)/bins. Guard the inclusive cutoff and the inverse-cell
            // consistency tolerance before rounding up to whole bins.
            const double reach = std::ceil(cutoff*norm*grid.bins[axis]+1.0e-8);
            if (!(reach < limit/2) || grid.bins[axis] > limit/count)
                throw std::length_error("Kokkos neighbor graph grid exceeds 32-bit indexing.");
            grid.reach[axis] = static_cast<int>(reach);
            count *= grid.bins[axis];
        }
        if (count >= limit-num_bins)
            throw std::length_error("Kokkos neighbor graph bin count exceeds 32-bit indexing.");
        num_bins += count;
    }
    const auto device_grids = Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace::memory_space(),
        Kokkos::View<CellGrid*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
            grids.data(), systems));
    Kokkos::View<int*> atom_system;
    if (segmented) {
        atom_system = Kokkos::View<int*>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "Neighbor atom systems"), num_nodes);
        const auto offsets = Kokkos::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace::memory_space(),
            Kokkos::View<const int*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(
                atom_offsets.data(), atom_offsets.size()));
        Kokkos::parallel_for("SymmetrixNeighborGraph::assign_systems",
            static_cast<int>(systems), KOKKOS_LAMBDA (int system) {
                for (int atom=offsets(system); atom<offsets(system+1); ++atom)
                    atom_system(atom) = system;
            });
    }
    auto host_positions = Kokkos::View<double*[3],Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged>(
            const_cast<double*>(positions.data()), num_nodes);
    auto host_cell = Kokkos::View<double*[3],Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged>(const_cast<double*>(cell.data()), 3*systems);
    auto host_inverse_cell = Kokkos::View<double*[3],Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged>(const_cast<double*>(inverse_cell.data()), 3*systems);
    auto device_positions = Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace::memory_space(), host_positions);
    auto device_cell = Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace::memory_space(), host_cell);
    auto device_inverse_cell = Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace::memory_space(), host_inverse_cell);

    auto graph = KokkosNeighborGraph{};
    graph.num_nodes = num_nodes;
    if (domain.rank >= 0) {
        if (domain.nx <= 0 || domain.ny <= 0 || domain.nz <= 0
            || domain.nx > std::numeric_limits<int>::max()/domain.ny/domain.nz
            || domain.rank >= domain.nx*domain.ny*domain.nz)
            throw std::invalid_argument("Invalid receiver domain");
        graph.owners = Kokkos::View<int*>("Receiver owners", num_nodes);
    }
    graph.num_neigh = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::num_neigh"), num_nodes);
    graph.receiver_offsets = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::receiver_offsets"), num_nodes+1);
    graph.wrapped_positions = Kokkos::View<double*[3]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::wrapped_positions"), num_nodes);
    graph.fractional_positions = Kokkos::View<double*[3]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::reference_fractional_positions"), num_nodes);
    auto wrapped_fractional_positions = Kokkos::View<double*[3]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::wrapped_fractional_positions"), num_nodes);
    auto wrap_shifts = Kokkos::View<int*[3]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::wrap_shifts"), num_nodes);

#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    // In cutoff units a component of a wrapped point is bounded by the
    // sum of the absolute lattice components. Each image index is at most
    // the stencil reach. Bound roundoff using the sum of operand magnitudes,
    // including cancellation across a periodic boundary.
    struct DistanceFilter {
        float lattice[3][3] = {};
        float inner = 0.0f;
        float outer = 0.0f;
    } filter;
    const double inverse_cutoff = 1.0/cutoff;
    auto scaled_positions = Kokkos::View<float*[3]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::scaled_positions"), num_nodes);
#endif

    auto execution_space = Kokkos::DefaultExecutionSpace{};
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::wrap_positions",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int atom) {
            const int system = segmented ? atom_system(atom) : 0;
            int owner = 0;
            double fractional[3];
            for (int axis=0; axis<3; ++axis) {
                double value = 0.0;
                for (int component=0; component<3; ++component)
                    value += device_positions(atom,component)
                        *device_inverse_cell(3*system+component,axis);
                graph.fractional_positions(atom,axis) = value;
                const int wrap = device_grids(system).reach[axis] == 0
                    ? 0 : static_cast<int>(floor(value));
                value -= wrap;
                fractional[axis] = value;
                wrapped_fractional_positions(atom,axis) = device_grids(system).reach[axis] == 0 ? 0.0 : value;
                wrap_shifts(atom,axis) = wrap;
                if (domain.rank >= 0) {
                    const int bins = axis == 0 ? domain.nx : (axis == 1 ? domain.ny : domain.nz);
                    const int bin = static_cast<int>(value*bins);
                    owner = owner*bins + (bin < bins ? bin : bins-1);
                }
            }
            if (domain.rank >= 0) graph.owners(atom) = owner;
            for (int component=0; component<3; ++component) {
                double value = 0.0;
                for (int axis=0; axis<3; ++axis)
                    value += fractional[axis]*device_cell(3*system+axis,component);
                graph.wrapped_positions(atom,component) = value;
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
                scaled_positions(atom,component) =
                    static_cast<float>(value*inverse_cutoff);
#endif
            }
        });

    auto atom_bins = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::atom_bins"), num_nodes);
    auto bin_sizes = Kokkos::View<int*>("SymmetrixNeighborGraph::bin_sizes", num_bins);
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::count_bins",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int atom) {
            const auto grid = device_grids(segmented ? atom_system(atom) : 0);
            const int bins_x = grid.bins[0], bins_y = grid.bins[1], bins_z = grid.bins[2];
            const int x = Kokkos::min(
                bins_x-1,
                static_cast<int>(wrapped_fractional_positions(atom,0)*bins_x));
            const int y = Kokkos::min(
                bins_y-1,
                static_cast<int>(wrapped_fractional_positions(atom,1)*bins_y));
            const int z = Kokkos::min(
                bins_z-1,
                static_cast<int>(wrapped_fractional_positions(atom,2)*bins_z));
            const int bin = grid.offset + flatten_bin(x,y,z,bins_x,bins_y);
            atom_bins(atom) = bin;
            Kokkos::atomic_fetch_add(&bin_sizes(bin), 1);
        });
    auto bin_offsets = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::bin_offsets"), num_bins+1);
    Kokkos::parallel_scan(
        "SymmetrixNeighborGraph::scan_bins",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_bins+1),
        KOKKOS_LAMBDA (const int bin, int& update, const bool final) {
            if (final)
                bin_offsets(bin) = update;
            if (bin < num_bins)
                update += bin_sizes(bin);
        });
    auto bin_cursors = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::bin_cursors"), num_bins);
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::initialize_bin_cursors",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_bins),
        KOKKOS_LAMBDA (const int bin) { bin_cursors(bin) = bin_offsets(bin); });
    auto bin_atoms = Kokkos::View<int*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::bin_atoms"), num_nodes);
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::fill_bins",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int atom) {
            const int index = Kokkos::atomic_fetch_add(
                &bin_cursors(atom_bins(atom)), 1);
            bin_atoms(index) = atom;
        });
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::sort_bin_atoms",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_bins),
        KOKKOS_LAMBDA (const int bin) {
            const int begin = bin_offsets(bin);
            const int end = bin_offsets(bin+1);
            for (int index=begin+1; index<end; ++index) {
                const int atom = bin_atoms(index);
                int insertion = index;
                while (insertion > begin && bin_atoms(insertion-1) > atom) {
                    bin_atoms(insertion) = bin_atoms(insertion-1);
                    --insertion;
                }
                bin_atoms(insertion) = atom;
            }
        });

    const double cutoff_squared = cutoff*cutoff;
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    // Bound each component's absolute error by 8 float epsilons times
    // the sum above (two positions, three scaled shifts and their sum).
    // Allow another factor of four for the norm and threshold rounding.
    // Keep the original double predicate for the complete uncertainty band.
    double magnitude = 1.0;
    for (int axis=0; axis<3; ++axis) {
        double largest = 0.0;
        for (int component=0; component<3; ++component) {
            const double value = cell[3*axis+component]*inverse_cutoff;
            largest = std::max(largest, std::abs(value));
            filter.lattice[axis][component] = static_cast<float>(value);
        }
        magnitude += (2.0+grids[0].reach[axis])*largest;
    }
    const double guard = 32.0*std::numeric_limits<float>::epsilon()*magnitude;
    if (!segmented && guard < 0.25 && std::isnormal(cutoff_squared)) {
        filter.inner = static_cast<float>((1.0-guard)*(1.0-guard));
        filter.outer = static_cast<float>((1.0+guard)*(1.0+guard));
    }
#endif
    // Small systems otherwise launch just a few blocks. Split each receiver's
    // z/y stencil into consecutive stripes so the prefix scan also preserves
    // the scalar builder's receiver and periodic-image order.
    int lanes = 1;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    // Preserve the batch policy. For single cells the tighter stencil
    // favors fewer lanes as the number of receivers grows. Bound the two
    // 64-bit scan arrays to about 8 MiB with the split enabled.
    if (num_nodes < (segmented ? 8192 : 1024))
        lanes = 32;
    else if (!segmented && num_nodes < 32768)
        lanes = 16;
#endif
    graph.stencil_lanes = lanes;
    const int work_items = num_nodes*lanes;
    auto edge_offsets = Kokkos::View<long long*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::edge_offsets"), work_items+1);
    auto edge_counts = Kokkos::View<long long*>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
            "SymmetrixNeighborGraph::edge_counts"), work_items);
    const auto count_or_fill = KOKKOS_LAMBDA (
            const int work, const bool fill,
            const Kokkos::View<int*> output_sources,
            const Kokkos::View<int*[3],Kokkos::LayoutRight> output_shifts,
            const Kokkos::View<double*[3],Kokkos::LayoutRight>
                output_fractional_xyz) {
        const int receiver = work/lanes;
        // Keeping zero-length rows preserves global source IDs and CSR order.
        if (domain.rank >= 0 && graph.owners(receiver) != domain.rank) {
            if (!fill) edge_counts(work) = 0;
            return;
        }
        const int system = segmented ? atom_system(receiver) : 0;
        const auto grid = device_grids(system);
        const int bins_x = grid.bins[0], bins_y = grid.bins[1], bins_z = grid.bins[2];
        const int reach_x = grid.reach[0], reach_y = grid.reach[1], reach_z = grid.reach[2];
        const int receiver_bin = atom_bins(receiver)-grid.offset;
        const int receiver_x = receiver_bin%bins_x;
        const int receiver_y = (receiver_bin/bins_x)%bins_y;
        const std::size_t bins_xy = static_cast<std::size_t>(bins_x)
            *static_cast<std::size_t>(bins_y);
        const int receiver_z = static_cast<int>(
            static_cast<std::size_t>(receiver_bin)/bins_xy);
        long long local_edge = 0;
        const std::size_t rows_y = 2*reach_y+1;
        const std::size_t rows = rows_y*(2*reach_z+1);
        const int lane = work%lanes;
        const auto begin = rows*lane/lanes;
        const auto end = rows*(lane+1)/lanes;
        for (std::size_t row=begin; row<end; ++row) {
            const int raw_z = receiver_z + static_cast<int>(row/rows_y)-reach_z;
            const int shift_z = floor_div(raw_z,bins_z);
            const int source_z = raw_z-shift_z*bins_z;
            const int raw_y = receiver_y + static_cast<int>(row%rows_y)-reach_y;
            const int shift_y = floor_div(raw_y,bins_y);
            const int source_y = raw_y-shift_y*bins_y;
            for (int dx=-reach_x; dx<=reach_x; ++dx) {
                const int raw_x = receiver_x+dx;
                const int shift_x = floor_div(raw_x,bins_x);
                const int source_x = raw_x-shift_x*bins_x;
                const int source_bin = grid.offset + flatten_bin(
                    source_x,source_y,source_z,bins_x,bins_y);
                for (int index=bin_offsets(source_bin);
                     index<bin_offsets(source_bin+1); ++index) {
                    const int source = bin_atoms(index);
                    if (source == receiver && shift_x == 0
                        && shift_y == 0 && shift_z == 0)
                        continue;
                    const int image[3] = {shift_x,shift_y,shift_z};
#if defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
                    float estimate = 0.0f;
                    if (filter.outer > 0.0f) {
                        for (int component=0; component<3; ++component) {
                            float delta = scaled_positions(source,component)
                                -scaled_positions(receiver,component);
                            for (int axis=0; axis<3; ++axis)
                                delta += image[axis]
                                    *filter.lattice[axis][component];
                            estimate += delta*delta;
                        }
                        if (estimate > filter.outer)
                            continue;
                    }
                    if (!(estimate < filter.inner))
#endif
                    {
                        double distance_squared = 0.0;
                        for (int component=0; component<3; ++component) {
                            double displacement = graph.wrapped_positions(
                                source,component)-graph.wrapped_positions(
                                    receiver,component);
                            for (int axis=0; axis<3; ++axis)
                                displacement += image[axis]
                                    *device_cell(3*system+axis,component);
                            distance_squared += displacement*displacement;
                        }
                        if (distance_squared > cutoff_squared)
                            continue;
                    }
                    if (fill) {
                        const std::size_t edge = static_cast<std::size_t>(
                            edge_offsets(work))
                            +static_cast<std::size_t>(local_edge);
                        const std::size_t coordinate_offset =
                            std::size_t(3)*edge;
                        output_sources(edge) = source;
                        if (output_shifts.extent(0) != 0)
                            for (int axis=0; axis<3; ++axis)
                                output_shifts.data()[coordinate_offset+axis] =
                                    image[axis]-wrap_shifts(source,axis)
                                    +wrap_shifts(receiver,axis);
                        if (output_fractional_xyz.extent(0) != 0)
                            for (int axis=0; axis<3; ++axis)
                                output_fractional_xyz.data()[
                                    coordinate_offset+axis] =
                                    wrapped_fractional_positions(source,axis)
                                    -wrapped_fractional_positions(receiver,axis)
                                    +image[axis];
                    }
                    ++local_edge;
                }
            }
        }
        if (!fill)
            edge_counts(work) = local_edge;
    };
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::count_edges",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, work_items),
        KOKKOS_LAMBDA (const int work) {
            count_or_fill(work, false, {}, {}, {});
        });
    Kokkos::parallel_scan(
        "SymmetrixNeighborGraph::scan_receivers",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, work_items+1),
        KOKKOS_LAMBDA (const int work, long long& update, const bool final) {
            if (final)
                edge_offsets(work) = update;
            if (work < work_items)
                update += edge_counts(work);
        });
    auto host_edge_count = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), Kokkos::subview(edge_offsets,work_items));
    if (host_edge_count()
            > static_cast<long long>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "Kokkos neighbor graph exceeds 32-bit edge indexing.");
    graph.num_edges = static_cast<std::size_t>(host_edge_count());
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::narrow_admitted_offsets",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, num_nodes+1),
        KOKKOS_LAMBDA (const int receiver) {
            const auto begin = edge_offsets(receiver*lanes);
            graph.receiver_offsets(receiver) = static_cast<int>(begin);
            if (receiver < num_nodes)
                graph.num_neigh(receiver) = static_cast<int>(
                    edge_offsets((receiver+1)*lanes)-begin);
        });
    if (output_factory) {
        output_factory(graph);
        const bool has_fractional_xyz =
            graph.fractional_xyz.extent(0) == graph.num_edges;
        const bool has_shifts = graph.shifts.extent(0) == graph.num_edges;
        if (graph.sources.extent(0) != graph.num_edges
            || (!has_fractional_xyz && !has_shifts)
            || (retain_shifts && !has_shifts))
            throw std::invalid_argument(
                "Kokkos neighbor graph output factory returned invalid extents.");
    } else {
        graph.sources = Kokkos::View<int*>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing,
                "SymmetrixNeighborGraph::sources"), graph.num_edges);
        if (retain_shifts)
            graph.shifts = Kokkos::View<int*[3],Kokkos::LayoutRight>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing,
                    "SymmetrixNeighborGraph::shifts"), graph.num_edges);
        graph.fractional_xyz = Kokkos::View<
            double*[3],Kokkos::LayoutRight>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing,
                "SymmetrixNeighborGraph::fractional_xyz"), graph.num_edges);
    }
    Kokkos::parallel_for(
        "SymmetrixNeighborGraph::fill_edges",
        Kokkos::RangePolicy<decltype(execution_space)>(
            execution_space, 0, work_items),
        KOKKOS_LAMBDA (const int work) {
            count_or_fill(
                work, true, graph.sources, graph.shifts,
                graph.fractional_xyz);
        });
    execution_space.fence("Symmetrix Kokkos neighbor graph construction");
    return graph;
}

} // namespace symmetrix::execution
