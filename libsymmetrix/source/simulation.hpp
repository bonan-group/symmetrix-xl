#pragma once
#include "foundation_pipeline_cursor.hpp"
#include <map>

namespace symmetrix::simulation {
using Values = std::vector<double>;
using Snapshot = std::map<std::string, Values>;
using Real = Kokkos::View<double *>;
using Int = Kokkos::View<int *>;
using Index = Kokkos::View<std::int64_t *>;

struct State {
    Real x, p, mass, cell, volume, energy, stress, force;
    Index offsets, ids;
    Int status, steps;
    // Cell momentum and cached cell kick, FIRE time step, mixing and streak.
    Real method;
    static constexpr int width = 21;
};

struct Protocol {
    enum Kind { fire, cell_fire, verlet, nvt, npt };
    Kind kind;
    double dt, kT, pressure, tau, ptau, inertia, fmax, smax, maxstep;
    std::uint64_t seed, phase;
};

// Adjust only when replacing a list. The previous width remains the
// displacement bound until the new candidates have actually been built.
KOKKOS_INLINE_FUNCTION double next_skin(double skin, int age) {
    if (age >= 2 && age <= 16)
        return Kokkos::min(1.5, skin + 0.5);
    if (age == 1 || age >= 64)
        return Kokkos::max(0.5, skin - 0.5);
    return skin;
}

class Session {
    using Cursor = foundation_pipeline::FoundationPipelineCursor<float>;
    MACEKokkos<float> &model;
    std::unique_ptr<Cursor> cursor;
    State state;
    bool adapt_skin;
    int systems, nodes;
    int search_lanes = 1;
    Real reference, basis, skins;
    Int owner, dirty, builds, counts, starts, ages;
    bool evaluated = false;
    bool failed = false;
    void set_geometry(const Values &, const Values &);

  public:
    void rebuild();
    Session(MACEKokkos<float> &, const std::vector<int> &types,
            const std::vector<std::int64_t> &offsets, const std::vector<std::int64_t> &ids,
            const Snapshot &, double skin, bool evaluate_initial = true, bool adaptive = false);
    ~Session();
    void evaluate();
    void geometry(const Values &, const Values &);
    std::pair<int, int> dlpack_device() const;
    template <typename T>
    void evaluate_positions(const T *positions, T *energies, T *forces);
    int num_nodes() const { return nodes; }
    int num_systems() const { return systems; }
    Snapshot neighbor_stats() const;
    Snapshot snapshot() const;
    void advance(Protocol, int steps, bool begin);
};
} // namespace symmetrix::simulation
