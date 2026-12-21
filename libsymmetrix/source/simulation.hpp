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

class Session {
    using Cursor = foundation_pipeline::FoundationPipelineCursor<float>;
    MACEKokkos<float> &model;
    std::unique_ptr<Cursor> cursor;
    State state;
    double skin;
    int systems, nodes;
    Real reference, basis;
    Int owner, dirty, builds, counts, starts;
    bool evaluated = false;
    bool failed = false;
    void set_geometry(const Values &, const Values &);

  public:
    void rebuild();
    Session(MACEKokkos<float> &, const std::vector<int> &types,
            const std::vector<std::int64_t> &offsets, const std::vector<std::int64_t> &ids,
            const Snapshot &, double skin, bool evaluate_initial = true);
    ~Session();
    void evaluate();
    void geometry(const Values &, const Values &);
    std::pair<int, int> dlpack_device() const;
    template <typename T>
    void evaluate_positions(const T *positions, T *energies, T *forces);
    int num_nodes() const { return nodes; }
    int num_systems() const { return systems; }
    Snapshot snapshot() const;
    void advance(Protocol, int steps, bool begin);
};
} // namespace symmetrix::simulation
