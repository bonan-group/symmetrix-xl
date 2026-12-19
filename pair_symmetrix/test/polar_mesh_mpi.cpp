// Build target symmetrix_polar_mesh_mpi_test in a mesh-enabled LAMMPS build.
// Run with mpiexec -n 2 or -n 3 to cover uneven slabs and frequency pencils.
#include "mace_polar_particle_mesh.hpp"
#include "polar_mesh_mpi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

template <typename Float>
void compare_mesh()
{
    using Workspace = symmetrix::mace_polar::PolarParticleMeshWorkspaceT<Float>;
    auto comm = std::make_shared<LAMMPS_NS::PolarMeshMPI<Float>>(MPI_COMM_WORLD);
    if (comm->size() < 2) throw std::runtime_error("Requires multiple MPI ranks");
    Workspace serial({}, 1, 1, 2, 2), distributed({}, 1, 1, 2, 2);
    distributed.neutral_workspace().set_collective(comm);
    const std::array<double, 9> cell{10., 0., 0., 1.5, 9., 0., -0.3, 1.2, 11.};
    const std::array<double, 2> widths{1.5, 3.0}, energy_seeds{0.6, -0.25};
    const std::vector<double> positions{0.1, 3.2, 10.9, 9.7, 4.3, 5.0, 3.4, 8.8, 6.1,
        8.2, 4.0, 0.1, -0.1, 0.2, 6.3, 4.3, 2.8, 5.6, 2.0, 3.1, 0.8};
    const auto atoms = positions.size() / 3;
    const auto first = atoms * comm->rank() / comm->size();
    const auto last = atoms * (comm->rank() + 1) / comm->size();
    std::vector<double> sources(atoms * 8), seeds(atoms * 16);
    for (std::size_t i = 0; i < sources.size(); ++i) sources[i] = 0.2 * std::sin(0.6 * i);
    for (std::size_t i = 0; i < seeds.size(); ++i) seeds[i] = 0.5 * std::cos(0.3 * i);
    const auto owned = [&](const std::vector<double>& all) {
        const auto stride = all.size() / atoms;
        return std::span(all).subspan(first * stride, (last - first) * stride);
    };
    const auto check = [&](const char* name, std::span<const double> actual,
                           std::span<const double> expected) {
        if (actual.size() != expected.size()) throw std::runtime_error(name);
        double max_error = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double error = std::abs(actual[i] - expected[i]) / (1.0 + std::abs(expected[i]));
            if (!std::isfinite(error)) throw std::runtime_error(name);
            max_error = std::max(max_error, error);
        }
        MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (comm->rank() == 0) std::cout << name << ' ' << max_error << '\n';
        if (max_error > (sizeof(Float) == 4 ? 2.e-5 : 1.e-11)) throw std::runtime_error(name);
    };
    for (const auto mesh : {std::array<std::int64_t, 3>{11, 13, 15}, {14, 12, 16}}) {
        const auto reference = serial.forward_channels(
            positions, sources, cell, {1, 1, 1}, 1.0, widths, mesh, 6, false, false);
        auto local = distributed.forward_channels(
            owned(positions), owned(sources), cell, {1, 1, 1}, 1.0, widths, mesh, 6, false, false);
        comm->sum_double(local.energies.data(), 2);
        check("energy", local.energies, reference.energies);
        check("features", local.features, owned(reference.features));

        const auto reverse = serial.reverse_channels(positions, sources, seeds, energy_seeds,
            cell, {1, 1, 1}, 1.0, widths, mesh, 6, false, false);
        auto adjoints = distributed.reverse_channels(owned(positions), owned(sources),
            owned(seeds), energy_seeds, cell, {1, 1, 1}, 1.0, widths, mesh, 6, false, false);
        comm->sum_double(adjoints.cell_adjoints.data(), 9);
        check("cell", adjoints.cell_adjoints, reverse.cell_adjoints);
        check("position", adjoints.position_adjoints, owned(reverse.position_adjoints));
        check("multipoles", adjoints.source_multipole_adjoints,
            owned(reverse.source_multipole_adjoints));
    }
}

}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    try {
        Kokkos::ScopeGuard runtime(argc, argv);
        compare_mesh<double>();
        compare_mesh<float>();
    } catch (const std::exception& error) {
        std::cerr << "Distributed PME parity failed for " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
