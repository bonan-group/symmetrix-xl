#include "simulation.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void bind_simulation(py::module_ &m) {
    using namespace symmetrix::simulation;
    py::class_<Session>(m, "_Simulation")
        .def(py::init<MACEKokkos<float> &, const std::vector<int> &,
                      const std::vector<std::int64_t> &, const std::vector<std::int64_t> &,
                      const Snapshot &, double>(),
             py::keep_alive<1, 2>())
        .def("snapshot", &Session::snapshot)
        .def("geometry", &Session::geometry)
        .def("evaluate", &Session::evaluate);
}
