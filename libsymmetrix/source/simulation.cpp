#include "simulation.hpp"
#include "simulation_math.hpp"

namespace symmetrix::simulation {
namespace {
template <class T> auto upload(const std::vector<T> &v, size_t n) {
    if (v.size() != n)
        throw std::invalid_argument("Bad packed simulation extent");
    Kokkos::View<T *> a("simulation state", n);
    Kokkos::deep_copy(
        a, Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(v.data(), n));
    return a;
}
template <class V> Values download(V v) {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
    return Values(host.data(), host.data() + host.size());
}

// Projection on reciprocal columns bounds every integer translation,
// including self images, arbitrary unwrapped coordinates and skew cells.
struct Images {
    State s;
    Int owner;
    Real skins;
    double cutoff;
    int lanes;
    KOKKOS_FUNCTION int enumerate(int i, int lane, int *sources, int *shifts) const {
        int b = owner(i);
        double radius = cutoff + skins(b);
        Matrix h = Matrix::read(&s.cell(9 * b)), inv = h.inverse();
        int count = 0;
        auto first = s.offsets(b), n = s.offsets(b + 1) - first;
        int end = static_cast<int>(first + n * (lane + 1) / lanes);
        for (int j = static_cast<int>(first + n * lane / lanes); j < end; j++) {
            double d[3];
            for (int k = 0; k < 3; k++)
                d[k] = s.x(3 * j + k) - s.x(3 * i + k);
            int lo[3], hi[3];
            for (int k = 0; k < 3; k++) {
                double center = -inv.dot(d, k), q = 0;
                for (int l = 0; l < 3; l++)
                    q += inv(l, k) * inv(l, k);
                double span = radius * Kokkos::sqrt(q) + 1e-8;
                if (!(Kokkos::abs(center) < 1e8 && span < 32))
                    return -1;
                lo[k] = int(Kokkos::ceil(center - span));
                hi[k] = int(Kokkos::floor(center + span));
            }
            for (int a = lo[0]; a <= hi[0]; a++)
                for (int c = lo[1]; c <= hi[1]; c++)
                    for (int e = lo[2]; e <= hi[2]; e++) {
                        if (i == j && a == 0 && c == 0 && e == 0)
                            continue;
                        double r2 = 0;
                        for (int k = 0; k < 3; k++) {
                            double r = d[k] + a * h(0, k) + c * h(1, k) + e * h(2, k);
                            r2 += r * r;
                        }
                        if (r2 > radius * radius)
                            continue;
                        if (count >= 1000000 || !(r2 > 1e-20))
                            return -1;
                        if (sources) {
                            sources[count] = j;
                            shifts[3 * count] = a;
                            shifts[3 * count + 1] = c;
                            shifts[3 * count + 2] = e;
                        }
                        count++;
                    }
        }
        return count;
    }
};
} // namespace
Session::Session(MACEKokkos<float> &evaluator, const std::vector<int> &types,
                 const std::vector<std::int64_t> &offsets, const std::vector<std::int64_t> &ids,
                 const Snapshot &input, double skin, bool evaluate_initial, bool adaptive)
    : model(evaluator), adapt_skin(adaptive), systems(ids.size()), nodes(types.size()) {
    if (nodes <= 0 || systems <= 0 || types.size() > 10000000 ||
        offsets.size() != ids.size() + 1 || offsets.front() != 0 || offsets.back() != nodes ||
        !(skin >= 0 && skin < 100) || !model.foundation_pipeline_ready() ||
        model.has_field_coupling)
        throw std::invalid_argument(
            "Expected nonempty staged MH0 bulk systems and a finite skin");
    std::vector<int> owners(nodes);
    for (int i = 0; i < systems; i++) {
        if (offsets[i] >= offsets[i + 1] || offsets[i + 1] > nodes)
            throw std::invalid_argument("Invalid atom ranges");
        std::fill(owners.begin() + offsets[i], owners.begin() + offsets[i + 1], i);
#ifdef KOKKOS_ENABLE_CUDA
        // A large batch of tiny systems already supplies enough parallel
        // rows. Split the source range only for long individual rows.
        if (nodes <= 65536 && offsets[i + 1] - offsets[i] >= 128)
            search_lanes = 32;
#endif
    }
    state.ids = upload(ids, systems);
    state.offsets = upload(offsets, systems + 1);
    owner = upload(owners, nodes);
    state.mass = upload(input.at("mass"), nodes);
    state.p = upload(input.at("p"), 3 * nodes);
    state.method = upload(input.at("method"), State::width * systems);
    state.status = Int("status", systems);
    state.steps = Int("steps", systems);
    state.energy = Real("energy", systems);
    state.volume = Real("volume", systems);
    reference = Real("build positions", 3 * nodes);
    basis = Real("build cells", 9 * systems);
    dirty = Int("dirty", systems);
    builds = Int("builds", systems);
    ages = Int("list ages", systems);
    skins = Real("list skins", systems);
    Kokkos::deep_copy(skins, skin);
    counts = Int("counts", nodes);
    starts = Int("starts", nodes);
    // Prepare species tables and the row permutation once. The session
    // exclusively owns this evaluator, with all connectivity supplied below.
    model.prepare_active_types(types);
    model.prepare_factorized_graph(nodes, types, std::vector<int>(nodes), {}, {});
    model.execution_prepared_geometry_invalid = Int("invalid", 1);
    set_geometry(input.at("x"), input.at("cell"));
    if (evaluate_initial)
        evaluate();
}
Session::~Session() = default;

void Session::set_geometry(const Values &positions, const Values &cells) {
    auto x = upload(positions, 3 * nodes);
    auto h = upload(cells, 9 * systems);
    state.x = x;
    state.cell = h;
    model.execution_prepared_positions = x;
    model.execution_prepared_batch_cells = h;
}

void Session::geometry(const Values &positions, const Values &cells) {
    set_geometry(positions, cells);
    evaluate();
}

void Session::rebuild() {
    auto ex = model.factorized_execution_space;
    auto s = state;
    auto ref = reference, base = basis;
    auto flags = dirty, generation = builds;
    auto widths = skins;
    auto age = ages;
    const bool adaptive = adapt_skin;
    double cutoff = model.r_cut;
    using Teams = Kokkos::TeamPolicy<decltype(ex)>;
    std::int64_t changes = 0;
    Kokkos::parallel_reduce(
        "check simulation skin", Teams(ex, systems, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Teams::member_type &team, std::int64_t &total) {
            int b = team.league_rank();
            double radius = cutoff + widths(b);
            auto h = Matrix::read(&s.cell(9 * b));
            s.volume(b) = h.det();
            if (!(h.det() > 1e-8 && h.norm() < 1e6)) {
                if (team.team_rank() == 0)
                    total += 100000000;
                return;
            }
            bool stale = !generation(b);
            if (!stale) {
                Matrix f = Matrix::read(&base(9 * b)).inverse() * h;
                double max2 = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, s.offsets(b), s.offsets(b + 1)),
                    [&](int i, double &largest) {
                        double d2 = 0;
                        for (int j = 0; j < 3; j++) {
                            double d = s.x(3 * i + j) - f.dot(&ref(3 * i), j);
                            d2 += d * d;
                        }
                        largest = Kokkos::isfinite(d2) ? Kokkos::max(largest, d2) : 1e30;
                    }, Kokkos::Max<double>(max2));
                for (int j = 0; j < 3; j++)
                    f(j, j) -= 1;
                stale = stale ||
                        !((1 - f.norm()) * radius - 2 * Kokkos::sqrt(max2) > cutoff + 1e-7);
            }
            if (team.team_rank() == 0) {
                flags(b) = stale;
                total += stale;
                if (adaptive && stale && generation(b))
                    widths(b) = next_skin(widths(b), age(b));
                age(b) = stale ? 1 : Kokkos::min(age(b) + 1, 64);
            }
        },
        changes);
    if (changes > systems)
        throw std::invalid_argument("Invalid simulation cell");
    if (!changes)
        return;
    // Consecutive source ranges preserve the serial image order. Only
    // dirty rows need offsets inside a row; clean rows copy the old list.
    const int lanes = search_lanes;
    Images images{s, owner, widths, cutoff, lanes};
    auto count = counts, old = starts;
    Int start("new starts", nodes);
    Int offsets("image stripe offsets", lanes == 1 ? 0 : std::size_t(nodes) * lanes);
    Kokkos::parallel_for(
        "count dirty images", Kokkos::RangePolicy(ex, 0, nodes * lanes), KOKKOS_LAMBDA(int work) {
            int i = work / lanes;
            if (!flags(images.owner(i)))
                return;
            int n = images.enumerate(i, work % lanes, nullptr, nullptr);
            if (lanes == 1)
                count(i) = n;
            else
                offsets(work) = n;
        });
    if (lanes > 1)
        Kokkos::parallel_for(
            "pack image stripes", Kokkos::RangePolicy(ex, 0, nodes), KOKKOS_LAMBDA(int i) {
                if (!flags(images.owner(i)))
                    return;
                int n = 0;
                for (int lane = 0; lane < lanes; ++lane) {
                    int work = i * lanes + lane;
                    int extra = offsets(work);
                    if (extra < 0 || n + extra > 1000000) {
                        count(i) = -1;
                        return;
                    }
                    offsets(work) = n;
                    n += extra;
                }
                count(i) = n;
            });
    std::int64_t size = 0;
    Kokkos::parallel_scan(
        "pack simulation rows", Kokkos::RangePolicy(ex, 0, nodes),
        KOKKOS_LAMBDA(int i, std::int64_t &n, bool final) {
            if (final)
                start(i) = int(n);
            n += count(i) < 0 ? 1000000000 : count(i);
        },
        size);
    if (size > 100000000)
        throw std::length_error("Invalid or excessive periodic image list");
    Int sources("sources", size), shifts("shifts", 3 * size), types("types", size),
        receivers("receivers", size);
    auto prev = model.execution_prepared_neigh_indices,
         translations = model.execution_prepared_batch_edge_shifts;
    auto species = model.execution_prepared_node_types;
    Kokkos::parallel_for(
        "fill simulation graph", Kokkos::RangePolicy(ex, 0, nodes * lanes), KOKKOS_LAMBDA(int work) {
            int i = work / lanes, lane = work % lanes;
            bool changed = flags(images.owner(i));
            int begin = 0, end = count(i);
            if (lanes > 1 && changed) {
                begin = offsets(work);
                if (lane + 1 < lanes)
                    end = offsets(work + 1);
            } else if (!changed) {
                begin = count(i) * lane / lanes;
                end = count(i) * (lane + 1) / lanes;
            }
            if (changed && end > begin) {
                int edge = start(i) + begin;
                images.enumerate(i, lane, sources.data() + edge, shifts.data() + 3 * edge);
            }
            for (int j = begin; j < end; j++) {
                int edge = start(i) + j;
                if (!changed) {
                    sources(edge) = prev(old(i) + j);
                    for (int k = 0; k < 3; k++)
                        shifts(3 * edge + k) = translations(3 * (old(i) + j) + k);
                }
                types(edge) = species(sources(edge));
                receivers(edge) = i;
            }
        });
    Index segments("edge offsets", systems + 1);
    Kokkos::parallel_for(
        "publish build references", Kokkos::RangePolicy(ex, 0, systems), KOKKOS_LAMBDA(int b) {
            segments(b) = start(s.offsets(b));
            if (b == 0)
                segments(segments.extent(0) - 1) = size;
            if (!flags(b))
                return;
            for (int k = 0; k < 9; k++)
                base(9 * b + k) = s.cell(9 * b + k);
            generation(b)++;
        });
    auto system = owner;
    Kokkos::parallel_for(
        "publish build positions", Kokkos::RangePolicy(ex, 0, nodes), KOKKOS_LAMBDA(int i) {
            if (flags(system(i)))
                for (int k = 0; k < 3; ++k)
                    ref(3 * i + k) = s.x(3 * i + k);
        });
    cursor.reset();
    starts = start;
    model.ensure_execution_result_capacity(nodes, nodes, size);
    model.execution_prepared_num_neigh = count;
    model.streamed_first_neigh = start;
    model.execution_prepared_neigh_indices = sources;
    model.execution_prepared_neigh_types = types;
    model.execution_edge_receivers = receivers;
    model.execution_prepared_batch_edge_shifts = shifts;
    model.execution_prepared_batch_edge_offsets = segments;
    model.factorized_prepared_geometry_segmented = true;
    auto version = ++model.factorized_graph_generation_counter;
    model.factorized_prepared_graph_generation = version;
    model.foundation_pipeline_graph_generation = version;
    model.factorized_prepared_geometry_graph_generation = version;
    model.foundation_pipeline_positions_geometry_generation = version;
    model.foundation_pipeline_active_stream_valid = false;
    cursor = std::make_unique<Cursor>(model, Values{}, Values{}, Values{});
}

void Session::evaluate() try {
    if (failed)
        throw std::logic_error("Simulation evaluation failed; repack before retrying");
    evaluated = false;
    rebuild();
    if (cursor->finished())
        cursor->reset();
    cursor->run_all();
    auto version = model.factorized_prepared_graph_generation;
    model.reduce_foundation_pipeline_atom_forces(version);
    model.reduce_foundation_pipeline_segmented_stress_device(state.offsets, state.volume,
                                                             version);
    state.force = model.atom_forces;
    state.stress = model.stress_tensor;
    auto s = state;
    auto energies = model.node_energies;
    Kokkos::parallel_for(
        "sum system energies",
        Kokkos::RangePolicy(model.factorized_execution_space, 0, systems),
        KOKKOS_LAMBDA(int b) {
            double sum = 0;
            for (int i = s.offsets(b); i < s.offsets(b + 1); i++)
                sum += energies(i);
            s.energy(b) = sum;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < i; j++) {
                    auto &a = s.stress(9 * b + 3 * i + j);
                    auto &c = s.stress(9 * b + 3 * j + i);
                    a = c = 0.5 * (a + c);
                }
        });
    evaluated = true;
} catch (...) {
    // A failed graph preparation or stage may have partially overwritten
    // state. Retry only through a newly packed session.
    failed = true;
    evaluated = false;
    model.factorized_execution_space.fence();
    throw;
}

std::pair<int, int> Session::dlpack_device() const {
    // DLPack uses the process-local device ordinal and standardized device types.
#ifdef KOKKOS_ENABLE_CUDA
    return {2, model.execution_cuda_device_ordinal()};
#elif defined(KOKKOS_ENABLE_HIP)
    return {10, model.factorized_execution_space.hip_device()};
#else
    return {1, 0};
#endif
}

template <typename T>
void Session::evaluate_positions(const T *positions, T *energies, T *forces) {
    if (failed)
        throw std::logic_error("Simulation evaluation failed; repack before retrying");
    using Space = typename Real::memory_space;
    using Input = Kokkos::View<const T *, Space, Kokkos::MemoryUnmanaged>;
    using Output = Kokkos::View<T *, Space, Kokkos::MemoryUnmanaged>;
    auto ex = model.factorized_execution_space;
    Input input(positions, 3 * nodes);
    Output energy(energies, systems), force(forces, 3 * nodes);
    auto x = state.x;
    evaluated = false;
    try {
        int invalid = 0;
        Kokkos::parallel_reduce(
            "import tensor positions", Kokkos::RangePolicy(ex, 0, 3 * nodes),
            KOKKOS_LAMBDA(int i, int &count) {
                double value = input(i);
                x(i) = value;
                count += !Kokkos::isfinite(value);
            }, invalid);
        if (invalid)
            throw std::invalid_argument("Expected finite tensor positions");
        evaluate();
        auto s = state;
        Kokkos::parallel_for(
            "export tensor energies", Kokkos::RangePolicy(ex, 0, systems),
            KOKKOS_LAMBDA(int i) { energy(i) = static_cast<T>(s.energy(i)); });
        Kokkos::parallel_for(
            "export tensor forces", Kokkos::RangePolicy(ex, 0, 3 * nodes),
            KOKKOS_LAMBDA(int i) { force(i) = static_cast<T>(s.force(i)); });
        // Imported and exported buffers belong to the external tensor producer.
        // All native accesses must complete before its capsule can be released.
        ex.fence();
    } catch (...) {
        ex.fence();
        throw;
    }
}

template void Session::evaluate_positions<float>(const float *, float *, float *);
template void Session::evaluate_positions<double>(const double *, double *, double *);

Snapshot Session::neighbor_stats() const {
    if (!evaluated)
        throw std::logic_error("No successful simulation evaluation");
    model.factorized_execution_space.fence();
    auto edges = download(model.execution_prepared_batch_edge_offsets);
    for (int i = 0; i < systems; ++i)
        edges[i] = edges[i + 1] - edges[i];
    edges.pop_back();
    return {{"skin", download(skins)}, {"builds", download(builds)},
            {"candidate_edges", std::move(edges)}};
}

Snapshot Session::snapshot() const {
    if (!evaluated)
        throw std::logic_error("No successful simulation evaluation");
    model.factorized_execution_space.fence();
    return {{"x", download(state.x)},
            {"p", download(state.p)},
            {"cell", download(state.cell)},
            {"energy", download(state.energy)},
            {"stress", download(state.stress)},
            {"force", download(state.force)},
            {"method", download(state.method)},
            {"steps", download(state.steps)},
            {"status", download(state.status)},
            {"builds", download(builds)},
            {"edges", {double(model.execution_prepared_neigh_indices.size())}}};
}
} // namespace symmetrix::simulation
