#include "mh1_pipeline_compact_graph.hpp"

#include "spherical_harmonic_device.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>

namespace symmetrix::mh1_pipeline {

namespace {

constexpr std::string_view reject_prefix = "mh1 compact graph";

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(std::string(reject_prefix) + ": " + message);
}

// One packed (index, code) diagnostic word. The reduction takes the minimum,
// so a race can never pair one candidate's index with another's code and the
// reported candidate is the lowest offending one.
inline constexpr std::int32_t diagnostic_code_radius = 1;
inline constexpr std::int32_t diagnostic_code_displacement = 2;
inline constexpr std::int32_t diagnostic_code_source = 3;
inline constexpr std::int32_t diagnostic_code_neighbour_species = 4;
inline constexpr std::int32_t diagnostic_code_node_species = 5;
inline constexpr std::uint64_t diagnostic_none = ~std::uint64_t{0};

KOKKOS_INLINE_FUNCTION
std::uint64_t diagnostic_pack(const std::int64_t index, const std::int32_t code)
{
    return (static_cast<std::uint64_t>(index) << 32)
        | static_cast<std::uint64_t>(static_cast<std::uint32_t>(code));
}

KOKKOS_INLINE_FUNCTION
std::int64_t diagnostic_index(const std::uint64_t packed)
{
    return static_cast<std::int64_t>(packed >> 32);
}

KOKKOS_INLINE_FUNCTION
std::int32_t diagnostic_code(const std::uint64_t packed)
{
    return static_cast<std::int32_t>(packed & 0xffffffffu);
}

// The receiver of a candidate from the candidate CSR (the receiver-major
// candidate list). `candidate` is inside [0, capacity).
KOKKOS_INLINE_FUNCTION
std::int32_t receiver_of(const std::int32_t* candidate_offsets,
    const std::int32_t num_nodes, const std::int64_t candidate)
{
    std::int32_t lower = 0;
    std::int32_t upper = num_nodes;
    while (lower + 1 < upper) {
        const std::int32_t middle = (lower + upper) / 2;
        if (candidate < candidate_offsets[middle])
            upper = middle;
        else
            lower = middle;
    }
    return lower;
}

// The pair-spline species index of a global type id, or -1 when absent.
KOKKOS_INLINE_FUNCTION
std::int32_t compact_species(const std::int32_t type,
    const std::int32_t* vocabulary, const std::size_t count)
{
    for (std::size_t index = 0; index < count; ++index)
        if (vocabulary[index] == type)
            return static_cast<std::int32_t>(index);
    return -1;
}

template <typename Scalar>
struct GeometryEvaluator {
    Mh1PipelineCompactGeometryT<Scalar> geometry;
    const std::int32_t* candidate_offsets = nullptr;
    const std::int32_t* sources = nullptr;
    const std::int32_t* neigh_types = nullptr;
    const std::int32_t* vocabulary = nullptr;
    std::size_t vocabulary_count = 0;
    const double* atom_displacements = nullptr;
    std::int32_t num_nodes = 0;

    // The candidate's receiver-to-source displacement in FP64. Returns false
    // (and names the code) when the geometry is invalid: a non-finite or
    // zero-length displacement, or an invalid supplied radius.
    KOKKOS_INLINE_FUNCTION
    bool evaluate(const std::int64_t candidate, double* vector, double& radius,
        std::int32_t& code) const
    {
        const std::int32_t receiver =
            receiver_of(candidate_offsets, num_nodes, candidate);
        const std::int32_t source = sources[candidate];
        if (geometry.mode == Mh1PipelineCompactMode::explicit_geometry) {
            const double supplied = geometry.radius[candidate];
            if (!Kokkos::isfinite(supplied) || !(supplied > 0.0)) {
                code = diagnostic_code_radius;
                return false;
            }
            radius = supplied;
            if (geometry.xyz == nullptr)
                return true;  // the forward-only harness: no direction input
            double squared = 0.0;
            for (int component = 0; component < 3; ++component) {
                const double value = geometry.xyz[3 * candidate + component];
                vector[component] = value;
                squared += value * value;
            }
            if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
                code = diagnostic_code_displacement;
                return false;
            }
            return true;
        }
        if (geometry.mode == Mh1PipelineCompactMode::positions
            || geometry.mode == Mh1PipelineCompactMode::cartesian_shifts) {
            double squared = 0.0;
            for (int component = 0; component < 3; ++component) {
                const double reference = geometry.reference_xyz[3 * candidate + component];
                // Match edge_vectors even at a cutoff crossing. Subtract
                // positions before adding the precomputed periodic shift.
                const double value =
                    geometry.mode == Mh1PipelineCompactMode::cartesian_shifts
                    ? (geometry.positions[3 * source + component]
                        - geometry.positions[3 * receiver + component]) + reference
                    : reference + atom_displacements[3 * source + component]
                        - atom_displacements[3 * receiver + component];
                vector[component] = value;
                squared += value * value;
            }
            if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
                code = diagnostic_code_displacement;
                return false;
            }
            radius = Kokkos::sqrt(squared);
            return true;
        }
        // segmented_positions: the edge's lattice shift times its segment
        // cell, added to the current position difference.
        std::int64_t lower = 0;
        std::int64_t upper = geometry.segment_count;
        while (lower + 1 < upper) {
            const std::int64_t middle = (lower + upper) / 2;
            if (candidate < geometry.segment_offsets[middle])
                upper = middle;
            else
                lower = middle;
        }
        double squared = 0.0;
        for (int component = 0; component < 3; ++component) {
            double value = geometry.positions[3 * source + component]
                - geometry.positions[3 * receiver + component];
            for (int lattice = 0; lattice < 3; ++lattice)
                value += geometry.edge_shifts[3 * candidate + lattice]
                    * geometry.segment_cells[9 * lower + 3 * lattice
                        + component];
            vector[component] = value;
            squared += value * value;
        }
        if (!Kokkos::isfinite(squared) || !(squared > 0.0)) {
            code = diagnostic_code_displacement;
            return false;
        }
        radius = Kokkos::sqrt(squared);
        return true;
    }
};

// One step of the per-atom minimum-image displacement (positions route): the
// prepared geometry's cell/inverse-cell/pbc, evaluated exactly like the
// materializing route did.
template <typename Scalar>
void launch_atom_displacements(Mh1PipelineCompactGraphT<Scalar>& graph,
    const Mh1PipelineCompactGeometryT<Scalar>& geometry,
    const std::size_t num_nodes)
{
    if (num_nodes == 0)
        return;
    // Only the positions routes read this array; allocate it here (growth-only)
    // instead of unconditionally for every staged walk.
    if (graph.atom_displacements.extent(0) < 3 * num_nodes)
        graph.atom_displacements = decltype(graph.atom_displacements)(
            "mh1 compact atom displacements", 3 * num_nodes);
    const auto positions = geometry.positions;
    const auto reference_positions = geometry.reference_positions;
    const auto cell = geometry.cell;
    const auto inverse_cell = geometry.inverse_cell;
    const auto pbc = geometry.pbc;
    const bool aligned = geometry.images_aligned;
    auto displacements = graph.atom_displacements;
    Kokkos::parallel_for("mh1 compact atom displacements",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0,
            static_cast<std::int64_t>(num_nodes)),
        KOKKOS_LAMBDA(const std::int64_t atom) {
            double delta[3];
            double fractional[3];
            for (int component = 0; component < 3; ++component)
                delta[component] = positions[3 * atom + component]
                    - reference_positions[3 * atom + component];
            if (aligned || (pbc[0] == 0 && pbc[1] == 0 && pbc[2] == 0)) {
                for (int component = 0; component < 3; ++component)
                    displacements(3 * atom + component) = delta[component];
                return;
            }
            for (int lattice = 0; lattice < 3; ++lattice) {
                fractional[lattice] = 0.0;
                for (int component = 0; component < 3; ++component)
                    fractional[lattice] += delta[component]
                        * inverse_cell[3 * component + lattice];
                if (pbc[lattice] != 0)
                    fractional[lattice] -=
                        Kokkos::floor(fractional[lattice] + 0.5);
            }
            for (int component = 0; component < 3; ++component) {
                double value = 0.0;
                for (int lattice = 0; lattice < 3; ++lattice)
                    value += fractional[lattice] * cell[3 * lattice + component];
                displacements(3 * atom + component) = value;
            }
        });
}

// The static topology sweep: candidate sources inside the node extent, every
// candidate species in this graph's pair-spline vocabulary, and every
// candidate species equal to its source node's species.
template <typename Scalar>
void launch_topology_validation(Mh1PipelineCompactGraphT<Scalar>& graph,
    const Mh1PipelineCompactTopologyT<Scalar>& topology)
{
    const auto num_nodes = static_cast<std::int32_t>(topology.source_count());
    const auto capacity = static_cast<std::int64_t>(topology.capacity);
    const auto* sources = topology.sources;
    const auto* neigh_types = topology.neigh_types;
    const auto* node_types = topology.node_types;
    const auto* vocabulary = topology.global_types;
    const std::size_t vocabulary_count = topology.global_type_count;
    auto diagnostic = graph.diagnostic;
    auto node_species = graph.node_types;
    auto global_nodes = graph.global_node_types;
    Kokkos::parallel_for("mh1 compact node species",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0,
            static_cast<std::int64_t>(num_nodes)),
        KOKKOS_LAMBDA(const std::int64_t node) {
            const std::int32_t compact =
                compact_species(node_types[node], vocabulary, vocabulary_count);
            node_species(node) = compact;
            global_nodes(node) = node_types[node];
            if (compact < 0)
                Kokkos::atomic_min(&diagnostic(0),
                    diagnostic_pack(node, diagnostic_code_node_species));
        });
    if (capacity == 0)
        return;
    Kokkos::parallel_for("mh1 compact candidate topology",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, capacity),
        KOKKOS_LAMBDA(const std::int64_t candidate) {
            const std::int32_t source = sources[candidate];
            if (source < 0 || source >= num_nodes) {
                Kokkos::atomic_min(&diagnostic(0),
                    diagnostic_pack(candidate, diagnostic_code_source));
                return;
            }
            const std::int32_t compact = compact_species(
                neigh_types[candidate], vocabulary, vocabulary_count);
            if (compact < 0) {
                Kokkos::atomic_min(&diagnostic(0),
                    diagnostic_pack(candidate,
                        diagnostic_code_neighbour_species));
                return;
            }
            // The compacted species is the edge's own vocabulary index. The
            // composition ABI carries per-edge species independently of the
            // source node (the whole-module route validates that equality on
            // its own input contract), so no cross-check happens here.
        });
}

// The compact harmonic fill uses `normalized_spherical_harmonic_values_from_direction`
// directly in `Scalar` (FP32 for float pipelines, FP64 for double pipelines).

template <int LMax, typename Scalar>
void launch_fill(Mh1PipelineCompactGraphT<Scalar>& graph,
    const GeometryEvaluator<Scalar>& evaluator, const bool have_harmonics,
    const std::size_t harmonics_extent, const double cutoff)
{
    const std::int64_t capacity = static_cast<std::int64_t>(graph.evaluated_capacity);
    if (capacity == 0)
        return;
    const auto flags = graph.active_flags;
    const auto compact_index = graph.compact_index;
    const auto compact = graph.candidate_of_edge;
    auto sources = graph.sources;
    auto neigh_types = graph.neigh_types;
    auto global_edges = graph.global_neigh_types;
    auto radius = graph.radius;
    auto unit_xyz = graph.unit_xyz;
    auto harmonics = graph.harmonics;
    const auto previous_sources = graph.previous_sources;
    const auto previous_neigh_types = graph.previous_neigh_types;
    auto diagnostic = graph.diagnostic;
    const Scalar* supplied = evaluator.geometry.harmonics;
    const std::int64_t extent = static_cast<std::int64_t>(harmonics_extent);
    Kokkos::parallel_for("mh1 compact fill",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, capacity),
        KOKKOS_LAMBDA(const std::int64_t candidate) {
            if (flags(candidate) == 0)
                return;
            double vector[3];
            double length = 0.0;
            std::int32_t code = 0;
            // Count and fill evaluate the same geometry; the strict cutoff is
            // re-checked so a row the count phase discarded is never
            // published, and an invalid candidate is reported by the count
            // pass only.
            if (!evaluator.evaluate(candidate, vector, length, code)
                || !(length < cutoff))
                return;
            const std::int64_t edge = compact_index(candidate);
            const std::int32_t source = evaluator.sources[candidate];
            const std::int32_t original = evaluator.neigh_types[candidate];
            // Compare before publishing: the row generation changes only
            // when the rows this run writes differ from the last published
            // rows.
            if (previous_sources(edge) != source
                || previous_neigh_types(edge) != original)
                Kokkos::atomic_max(&diagnostic(1), std::uint64_t{1});
            compact(edge) = candidate;
            sources(edge) = source;
            neigh_types(edge) = compact_species(original,
                evaluator.vocabulary, evaluator.vocabulary_count);
            global_edges(edge) = original;
            radius(edge) = length;
            Scalar* row = &harmonics(edge * extent);
            // Only the explicit-geometry harness omits a displacement input;
            // the positions routes always carry their geometry and emit the
            // compact direction and harmonics in registers.
            if (evaluator.geometry.mode
                    == Mh1PipelineCompactMode::explicit_geometry
                && evaluator.geometry.xyz == nullptr) {
                // Forward-only harness compaction: the caller supplied the
                // harmonic table; there is no direction input to emit.
                const Scalar* source_row = supplied + candidate * extent;
                for (std::int64_t index = 0; index < extent; ++index)
                    row[index] = source_row[index];
                return;
            }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            Scalar unit_scalar[3];
            if constexpr (sizeof(Scalar) == 4) {
                const float inv_len = 1.0f / static_cast<float>(length);
                for (int component = 0; component < 3; ++component)
                    unit_scalar[component] = static_cast<Scalar>(
                        static_cast<float>(vector[component]) * inv_len);
            } else {
                for (int component = 0; component < 3; ++component)
                    unit_scalar[component] = static_cast<Scalar>(
                        vector[component] / length);
            }
            for (int component = 0; component < 3; ++component)
                unit_xyz(3 * edge + component) = unit_scalar[component];
            if (have_harmonics) {
                const Scalar* source_row = supplied + candidate * extent;
                for (std::int64_t index = 0; index < extent; ++index)
                    row[index] = source_row[index];
                return;
            }
            constexpr int size = (LMax + 1) * (LMax + 1);
            Scalar values[size];
            normalized_spherical_harmonic_values_from_direction<LMax>(
                unit_scalar, values);
            for (int index = 0; index < size; ++index)
                row[index] = values[index];
#else
            double unit64[3];
            for (int component = 0; component < 3; ++component) {
                // Division (not a reciprocal multiply) keeps the host unit
                // direction bit-identical to the full-edge normalization.
                unit64[component] = vector[component] / length;
                unit_xyz(3 * edge + component)
                    = static_cast<Scalar>(unit64[component]);
            }
            if (have_harmonics) {
                const Scalar* source_row = supplied + candidate * extent;
                for (std::int64_t index = 0; index < extent; ++index)
                    row[index] = source_row[index];
                return;
            }
            constexpr int size = (LMax + 1) * (LMax + 1);
            double values[size];
            normalized_spherical_harmonic_values_from_direction<LMax>(
                unit64, values);
            for (int index = 0; index < size; ++index)
                row[index] = static_cast<Scalar>(values[index]);
#endif
        });
}

} // namespace

template <typename Scalar>
void Mh1PipelineCompactGraphT<Scalar>::ensure(const std::size_t nodes,
    const std::size_t candidate_capacity, const std::size_t harmonic_extent,
    const std::size_t requested_type_count)
{
    if (sized_for(nodes, candidate_capacity, harmonic_extent,
            requested_type_count))
        return;
    // Growth-only like every other workspace buffer: a smaller graph keeps
    // the existing allocations (and data pointers), so a repeated evaluation
    // on a shrunk graph moves nothing. The producer still records the
    // evaluation's logical extents.
    num_nodes = std::max(num_nodes, nodes);
    capacity = std::max(capacity, candidate_capacity);
    type_count = std::max(type_count, requested_type_count);
    harmonics_extent = harmonic_extent;
    l_max = harmonic_extent == 0
        ? 0 : static_cast<std::size_t>(
            std::llround(std::sqrt(static_cast<double>(harmonic_extent)))) - 1;
    receiver_offsets = index_view("mh1 compact receiver offsets", num_nodes + 1);
    active_counts = index_view("mh1 compact active counts", num_nodes);
    candidate_offsets = index_view("mh1 compact candidate offsets",
        num_nodes + 1);
    compact_index = offset_view("mh1 compact index", capacity);
    candidate_of_edge = offset_view("mh1 compact candidates", capacity);
    active_flags = index_view("mh1 compact flags", capacity);
    sources = index_view("mh1 compact sources", capacity);
    neigh_types = index_view("mh1 compact neighbour types", capacity);
    const std::size_t type_slots = num_nodes * (type_count + 1);
    type_offsets = index_view("mh1 compact type offsets", type_slots);
    type_counts = index_view("mh1 compact type counts", type_slots);
    type_edges = index_view("mh1 compact type edges", capacity);
    radius = double_view("mh1 compact radius", capacity);
    unit_xyz = scalar_view("mh1 compact unit directions", 3 * capacity);
    harmonics = scalar_view("mh1 compact harmonics",
        capacity * harmonic_extent);
    node_types = index_view("mh1 compact node types", num_nodes);
    global_node_types = index_view("mh1 compact global node types", num_nodes);
    global_neigh_types = index_view("mh1 compact global neighbour types",
        capacity);
    directed_forces = double_view("mh1 compact directed forces",
        3 * capacity);
    diagnostic = diagnostic_view("mh1 compact diagnostic", 2);
    previous_node_types = index_view("mh1 compact previous node types",
        num_nodes);
    previous_sources = index_view("mh1 compact previous sources", capacity);
    previous_neigh_types = index_view("mh1 compact previous neighbour types",
        capacity);
    previous_active_edges = offset_view("mh1 compact previous active edges", 1);
    // A (re)allocation drops the saved stream: the next producer run always
    // publishes a generation, even if the new stream happens to look empty.
    row_generation_published = false;
    ready = false;
    // `atom_displacements` (positions routes) and `zbl_xyz` (the ZBL arm) are
    // allocated by the producers that read them, not unconditionally here.
}

template <typename Scalar>
bool Mh1PipelineCompactGraphT<Scalar>::sized_for(const std::size_t nodes,
    const std::size_t candidate_capacity, const std::size_t harmonic_extent,
    const std::size_t requested_type_count) const
{
    return num_nodes >= nodes && capacity >= candidate_capacity
        && harmonics_extent == harmonic_extent
        && type_count >= requested_type_count
        && receiver_offsets.extent(0) == num_nodes + 1
        && type_offsets.extent(0) == num_nodes * (type_count + 1);
}

template <typename Scalar>
void compact_mh1_pipeline_graph(Mh1PipelineCompactGraphT<Scalar>& graph,
    const Mh1PipelineCompactTopologyT<Scalar>& topology,
    const Mh1PipelineCompactGeometryT<Scalar>& geometry,
    const bool validate_topology)
{
    if (topology.num_nodes == 0)
        reject("the candidate topology has no receivers");
    if (!(topology.cutoff > 0.0) || !(topology.cutoff < 1.0e300))
        reject("the cutoff must be a positive finite length");
    if (topology.capacity > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max()))
        reject("the candidate capacity exceeds the 32-bit graph ABI");
    if (topology.global_type_count == 0 || topology.global_types == nullptr)
        reject("the pair-spline species vocabulary is empty");
    if (graph.harmonics_extent == 0)
        reject("the harmonic extent is zero");
    // The dynamic emission dispatch covers l_max 0-6: the extent must be the
    // square of one of them.
    bool supported = false;
    for (std::size_t l_max = 0; l_max <= 6; ++l_max)
        supported = supported
            || graph.harmonics_extent == (l_max + 1) * (l_max + 1);
    if (!supported)
        reject("the harmonic extent "
            + std::to_string(graph.harmonics_extent)
            + " is not an l_max 0-6 harmonic width");
    if (topology.source_count() < topology.num_nodes
        || topology.source_count() > graph.num_nodes
        || topology.capacity > graph.capacity)
        reject("the candidate topology extents ("
            + std::to_string(topology.num_nodes) + ", "
            + std::to_string(topology.capacity)
            + ") exceed the compact workspace ("
            + std::to_string(graph.num_nodes) + ", "
            + std::to_string(graph.capacity) + ")");
    if (topology.num_neigh == nullptr)
        reject("the candidate CSR is null");
    if (topology.capacity > 0
        && (topology.sources == nullptr || topology.neigh_types == nullptr))
        reject("the candidate source/species arrays are null");
    if (topology.node_types == nullptr)
        reject("the candidate node-type array is null");
    switch (geometry.mode) {
    case Mh1PipelineCompactMode::explicit_geometry:
        if (topology.capacity > 0 && geometry.radius == nullptr)
            reject("the explicit-geometry route needs a radius array");
        if (geometry.xyz == nullptr && geometry.harmonics == nullptr
            && topology.capacity > 0)
            reject("the explicit-geometry route needs a displacement array "
                "or the caller's harmonic table");
        break;
    case Mh1PipelineCompactMode::cartesian_shifts:
        if (geometry.positions == nullptr
            || (topology.capacity > 0 && geometry.reference_xyz == nullptr))
            reject("the Cartesian shift route needs positions and translations");
        break;
    case Mh1PipelineCompactMode::positions:
        if (geometry.positions == nullptr
            || geometry.reference_positions == nullptr
            || (topology.capacity > 0 && geometry.reference_xyz == nullptr)
            || geometry.cell == nullptr || geometry.inverse_cell == nullptr
            || geometry.pbc == nullptr)
            reject("the positions route needs positions, reference geometry, "
                "cell, inverse cell, and pbc");
        break;
    case Mh1PipelineCompactMode::segmented_positions:
        if (geometry.positions == nullptr || geometry.edge_shifts == nullptr
            || geometry.segment_cells == nullptr
            || geometry.segment_offsets == nullptr
            || geometry.segment_count <= 0)
            reject("the segmented positions route needs positions, edge "
                "shifts, segment cells, and segment offsets");
        break;
    }

    // The segmentation is sized by the species vocabulary; a workspace
    // prepared before this evaluation may still be one type short. This runs
    // only after every static rejection, so a refused input leaves the
    // workspace untouched.
    if (graph.type_count < topology.global_type_count)
        graph.ensure(graph.num_nodes, graph.capacity, graph.harmonics_extent,
            topology.global_type_count);

    // The evaluation's logical extents: the workspace may be larger after a
    // growth-only shrink, so consumers publish and reduce only this prefix.
    graph.evaluated_num_nodes = topology.num_nodes;
    graph.evaluated_capacity = topology.capacity;
    graph.evaluated_type_count = topology.global_type_count;

    const auto num_nodes = static_cast<std::int32_t>(topology.num_nodes);
    const auto capacity = static_cast<std::int64_t>(topology.capacity);
    const auto* num_neigh = topology.num_neigh;

    // The candidate CSR (receiver-major candidate offsets) and its tail.
    auto candidate_offsets = graph.candidate_offsets;
    Kokkos::parallel_scan("mh1 compact candidate offsets",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int32_t>>(0, num_nodes),
        KOKKOS_LAMBDA(const std::int32_t node, std::int32_t& update,
            const bool final) {
            if (final)
                candidate_offsets(node) = update;
            update += num_neigh[node];
        });
    auto diagnostic = graph.diagnostic;
    Kokkos::parallel_for("mh1 compact tail and diagnostic init", 1,
        KOKKOS_LAMBDA(const int) {
            candidate_offsets(num_nodes) = candidate_offsets(num_nodes - 1)
                + num_neigh[num_nodes - 1];
            diagnostic(0) = diagnostic_none;
            diagnostic(1) = 0;
        });
    if (validate_topology) {
        launch_topology_validation(graph, topology);
        ++graph.topology_generation;
    } else if (graph.node_types.extent(0)
        < topology.source_count()) {
        // The workspace is growth-only: a shrunk graph keeps the larger
        // allocation, and its current species rows are still valid. Only a
        // request larger than the allocation needs a re-validation.
        reject("topology reuse needs the prepared node species");
    }

    // The published node species are part of the stream identity: compare
    // them with the previous run's rows before the fill publishes this run.
    {
        const auto global_nodes = graph.global_node_types;
        const auto previous_nodes = graph.previous_node_types;
        Kokkos::parallel_for("mh1 compact stream node compare",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::int64_t>>(0,
                static_cast<std::int64_t>(topology.num_nodes)),
            KOKKOS_LAMBDA(const std::int64_t node) {
                if (global_nodes(node) != previous_nodes(node))
                    Kokkos::atomic_max(&diagnostic(1), std::uint64_t{1});
            });
    }

    // The minimum-image atom displacements of the positions route.
    if (geometry.mode == Mh1PipelineCompactMode::positions)
        launch_atom_displacements(graph, geometry, topology.source_count());

    GeometryEvaluator<Scalar> evaluator;
    evaluator.geometry = geometry;
    evaluator.candidate_offsets = graph.candidate_offsets.data();
    evaluator.sources = topology.sources;
    evaluator.neigh_types = topology.neigh_types;
    evaluator.vocabulary = topology.global_types;
    evaluator.vocabulary_count = topology.global_type_count;
    evaluator.atom_displacements = graph.atom_displacements.data();
    evaluator.num_nodes = num_nodes;

    // count: validate every candidate and mark the strict-cutoff actives.
    auto flags = graph.active_flags;
    const double cutoff = topology.cutoff;
    Kokkos::parallel_for("mh1 compact count",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, capacity),
        KOKKOS_LAMBDA(const std::int64_t candidate) {
            double vector[3];
            double length = 0.0;
            std::int32_t code = 0;
            if (!evaluator.evaluate(candidate, vector, length, code)) {
                Kokkos::atomic_min(&diagnostic(0),
                    diagnostic_pack(candidate, code));
                flags(candidate) = 0;
                return;
            }
            flags(candidate) = length < cutoff ? 1 : 0;
            if (flags(candidate) == 0)
                return;
            // The compaction publishes this candidate's compact species, so
            // the vocabulary membership must hold on the topology-reuse path
            // too (the static sweep is skipped there). This is the same
            // diagnostic the validation sweep uses; it is read back below.
            // The reuse path has no public injection route, so this branch is
            // covered by construction rather than by a test hook.
            if (compact_species(evaluator.neigh_types[candidate],
                    evaluator.vocabulary, evaluator.vocabulary_count) < 0)
                Kokkos::atomic_min(&diagnostic(0),
                    diagnostic_pack(candidate,
                        diagnostic_code_neighbour_species));
        });

    // The diagnostic pair is read back once, after the fill: the invalid
    // candidates have flag 0 and are never published, so the scan and fill
    // can run before the refusal without exposing a rejected row.

    // scan: 64-bit flattened active offsets and the per-receiver counts.
    auto compact_index = graph.compact_index;
    Kokkos::parallel_scan("mh1 compact index",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, capacity),
        KOKKOS_LAMBDA(const std::int64_t candidate, std::int64_t& update,
            const bool final) {
            if (final)
                compact_index(candidate) = update;
            update += flags(candidate);
        });

    auto counts = graph.active_counts;
    auto candidate_offsets_read = graph.candidate_offsets;
    Kokkos::parallel_for("mh1 compact receiver counts",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int32_t>>(0, num_nodes),
        KOKKOS_LAMBDA(const std::int32_t receiver) {
            std::int32_t total = 0;
            for (std::int32_t candidate = candidate_offsets_read(receiver);
                 candidate < candidate_offsets_read(receiver + 1);
                 ++candidate)
                total += flags(candidate);
            counts(receiver) = total;
        });
    auto offsets = graph.receiver_offsets;
    Kokkos::parallel_scan("mh1 compact receiver offsets",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int32_t>>(0, num_nodes),
        KOKKOS_LAMBDA(const std::int32_t receiver, std::int32_t& update,
            const bool final) {
            if (final)
                offsets(receiver) = update;
            update += counts(receiver);
        });
    {
        const auto previous_active = graph.previous_active_edges;
        Kokkos::parallel_for("mh1 compact receiver tail and extent compare", 1,
            KOKKOS_LAMBDA(const int) {
                const std::int32_t total =
                    offsets(num_nodes - 1) + counts(num_nodes - 1);
                offsets(num_nodes) = total;
                if (total != previous_active(0))
                    Kokkos::atomic_max(&diagnostic(1), std::uint64_t{1});
            });
    }

    // fill: one compact row per active candidate, in ascending order.
    const bool have_harmonics = geometry.harmonics != nullptr;
    const std::size_t harmonics_extent = graph.harmonics_extent;
    switch (graph.l_max) {
    case 0:
        launch_fill<0>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    case 1:
        launch_fill<1>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    case 2:
        launch_fill<2>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    case 3:
        launch_fill<3>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    case 4:
        launch_fill<4>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    case 5:
        launch_fill<5>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    default:
        launch_fill<6>(graph, evaluator, have_harmonics, harmonics_extent,
            cutoff);
        break;
    }

    // The one retained diagnostic readback: the lowest invalid candidate (or
    // the static topology refusal the validation sweep recorded) and whether
    // this run published a stream different from the previous run's.
    std::uint64_t reported = diagnostic_none;
    std::uint64_t row_changed = 0;
    {
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            graph.diagnostic);
        reported = host(0);
        row_changed = host(1);
    }
    if (reported != diagnostic_none) {
        const std::int64_t index = diagnostic_index(reported);
        switch (diagnostic_code(reported)) {
        case diagnostic_code_radius:
            reject("candidate " + std::to_string(index)
                + " has a non-finite or non-positive radius");
        case diagnostic_code_displacement:
            reject("candidate " + std::to_string(index)
                + " has a non-finite or zero-length displacement");
        case diagnostic_code_source:
            reject("candidate " + std::to_string(index)
                + " names a source outside the node extent");
        case diagnostic_code_neighbour_species:
            reject("candidate " + std::to_string(index)
                + " has a species outside the pair-spline vocabulary");
        case diagnostic_code_node_species:
            reject("node " + std::to_string(index)
                + " has a species outside the pair-spline vocabulary");
        default:
            reject("candidate " + std::to_string(index)
                + " has an unknown topology diagnostic");
        }
    }

    // Publish the row generation. A rebuild that reproduces the previous
    // declared rows keeps the generation, so a consumer's derived table stays
    // valid; a new allocation or any changed row advances it.
    if (row_changed != 0 || !graph.row_generation_published) {
        ++graph.row_generation;
        graph.row_generation_published = true;
        const auto global_nodes = graph.global_node_types;
        const auto previous_nodes = graph.previous_node_types;
        const auto published_sources = graph.sources;
        // The compact-type mapping consumes the declared (graph-local) edge
        // species, not the vocabulary index the radial split uses.
        const auto published_global_edges = graph.global_neigh_types;
        auto previous_sources = graph.previous_sources;
        auto previous_neigh_types = graph.previous_neigh_types;
        auto previous_active = graph.previous_active_edges;
        const auto published_offsets = graph.receiver_offsets;
        const std::int64_t published_capacity =
            static_cast<std::int64_t>(graph.capacity);
        Kokkos::parallel_for("mh1 compact stream node publish",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::int64_t>>(0,
                static_cast<std::int64_t>(topology.num_nodes)),
            KOKKOS_LAMBDA(const std::int64_t node) {
                previous_nodes(node) = global_nodes(node);
            });
        Kokkos::parallel_for("mh1 compact stream row publish",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                Kokkos::IndexType<std::int64_t>>(0, published_capacity),
            KOKKOS_LAMBDA(const std::int64_t edge) {
                if (edge >= published_offsets(num_nodes))
                    return;
                previous_sources(edge) = published_sources(edge);
                previous_neigh_types(edge) = published_global_edges(edge);
            });
        Kokkos::parallel_for("mh1 compact stream extent publish", 1,
            KOKKOS_LAMBDA(const int) {
                previous_active(0) = published_offsets(num_nodes);
            });
    }

    // The type segmentation is rebuilt with every compaction (the active set
    // is graph-static only within one producer run). It is additive: the
    // receiver-major `sources`/`neigh_types` rows above keep their ascending
    // candidate order; this pass only derives the parallel
    // (receiver, source species) ranges and the type-sorted edge stream.
    //
    // The count pass above rejects an active edge whose species is outside the
    // vocabulary, so the terminal bucket below is unreachable for admitted
    // input; routing an unexpected row there (rather than dropping it) keeps
    // the terminal offset plus terminal count equal to the receiver end.
    const std::int32_t type_count =
        static_cast<std::int32_t>(topology.global_type_count);
    const std::int32_t type_stride = type_count + 1;
    auto type_counts = graph.type_counts;
    auto type_offsets = graph.type_offsets;
    auto type_edges = graph.type_edges;
    auto type_receiver_offsets = graph.receiver_offsets;
    auto compact_neigh_types = graph.neigh_types;
    Kokkos::parallel_for("mh1 compact type counts",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int32_t>>(0, num_nodes),
        KOKKOS_LAMBDA(const std::int32_t receiver) {
            const std::int64_t base =
                static_cast<std::int64_t>(receiver) * type_stride;
            for (std::int32_t species = 0; species <= type_count; ++species)
                type_counts(base + species) = 0;
            for (std::int32_t edge = type_receiver_offsets(receiver);
                 edge < type_receiver_offsets(receiver + 1); ++edge) {
                const std::int32_t species = compact_neigh_types(edge);
                type_counts(base + ((species >= 0 && species < type_count)
                                        ? species
                                        : type_count))
                    += 1;
            }
        });
    Kokkos::parallel_scan("mh1 compact type offsets",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0,
            static_cast<std::int64_t>(num_nodes) * type_stride),
        KOKKOS_LAMBDA(const std::int64_t slot, std::int32_t& update,
            const bool final) {
            if (final)
                type_offsets(slot) = update;
            update += type_counts(slot);
        });
    Kokkos::parallel_for("mh1 compact type scatter",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int32_t>>(0, num_nodes),
        KOKKOS_LAMBDA(const std::int32_t receiver) {
            const std::int64_t base =
                static_cast<std::int64_t>(receiver) * type_stride;
            // Reuse the counts row as the per-species cursor, then restore
            // the counts from the untouched offsets.
            for (std::int32_t species = 0; species <= type_count; ++species)
                type_counts(base + species) = type_offsets(base + species);
            for (std::int32_t edge = type_receiver_offsets(receiver);
                 edge < type_receiver_offsets(receiver + 1); ++edge) {
                const std::int32_t species = compact_neigh_types(edge);
                const std::int32_t bucket =
                    (species >= 0 && species < type_count) ? species
                                                           : type_count;
                type_edges(type_counts(base + bucket)++) = edge;
            }
            for (std::int32_t species = 0; species < type_count; ++species)
                type_counts(base + species) =
                    type_offsets(base + species + 1)
                    - type_offsets(base + species);
            // The terminal slot is zero for admitted input; its restored
            // count keeps `terminal offset + terminal count` at the receiver
            // end even if an unexpected row ever reached this pass.
            type_counts(base + type_count) =
                type_receiver_offsets(receiver + 1)
                - type_offsets(base + type_count);
        });

    graph.ready = true;
    ++graph.geometry_generation;
}

template <typename Scalar>
void fill_mh1_pipeline_zbl_displacements(
    const Mh1PipelineCompactGraphT<Scalar>& graph)
{
    // The workspace is growth-only, so the allocation may still cover a
    // larger graph. The fill must use THIS evaluation's logical extents:
    // reading the stale allocation tail would under-fill the current active
    // rows and silently drop the ZBL force contribution.
    const std::int64_t capacity =
        static_cast<std::int64_t>(graph.evaluated_capacity);
    if (capacity == 0)
        return;
    const auto offsets = graph.receiver_offsets;
    const auto radius = graph.radius;
    const auto unit_xyz = graph.unit_xyz;
    auto zbl_xyz = graph.zbl_xyz;
    const std::int32_t num_nodes =
        static_cast<std::int32_t>(graph.evaluated_num_nodes);
    if (num_nodes <= 0)
        return;
    // Guarded by the device active tail; inactive rows stay untouched.
    Kokkos::parallel_for("mh1 compact zbl displacements",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::int64_t>>(0, capacity),
        KOKKOS_LAMBDA(const std::int64_t edge) {
            if (edge >= offsets(num_nodes)) return;
            for (int component = 0; component < 3; ++component)
                zbl_xyz(3 * edge + component) = radius(edge)
                    * static_cast<double>(unit_xyz(3 * edge + component));
        });
}

template struct Mh1PipelineCompactGraphT<float>;
template struct Mh1PipelineCompactGraphT<double>;

template void compact_mh1_pipeline_graph<float>(
    Mh1PipelineCompactGraphT<float>&,
    const Mh1PipelineCompactTopologyT<float>&,
    const Mh1PipelineCompactGeometryT<float>&, bool);
template void compact_mh1_pipeline_graph<double>(
    Mh1PipelineCompactGraphT<double>&,
    const Mh1PipelineCompactTopologyT<double>&,
    const Mh1PipelineCompactGeometryT<double>&, bool);

template void fill_mh1_pipeline_zbl_displacements<float>(
    const Mh1PipelineCompactGraphT<float>&);
template void fill_mh1_pipeline_zbl_displacements<double>(
    const Mh1PipelineCompactGraphT<double>&);

} // namespace symmetrix::mh1_pipeline
