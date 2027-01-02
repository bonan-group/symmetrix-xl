#include "simulation.hpp"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
// The legacy DLPack managed-tensor ABI. Keep this small declaration local so
// the optional tensor bridge does not introduce a build dependency on PyTorch.
struct DLDevice {
    int32_t device_type, device_id;
};
struct DLDataType {
    uint8_t code, bits;
    uint16_t lanes;
};
struct DLTensor {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape, *strides;
    uint64_t byte_offset;
};
struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(DLManagedTensor *);
};

class ManagedTensor {
    DLManagedTensor *managed;

  public:
    explicit ManagedTensor(const py::capsule &capsule)
        : managed(static_cast<DLManagedTensor *>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"))) {
        if (!managed)
            throw py::error_already_set();
        if (PyCapsule_SetName(capsule.ptr(), "used_dltensor") != 0)
            throw py::error_already_set();
    }
    ManagedTensor(const ManagedTensor &) = delete;
    ManagedTensor &operator=(const ManagedTensor &) = delete;
    ~ManagedTensor() {
        if (managed->deleter)
            managed->deleter(managed);
    }
    const DLTensor &tensor() const { return managed->dl_tensor; }
};

void *validate_tensor(const DLTensor &tensor, std::pair<int, int> device,
                      std::initializer_list<int64_t> shape, int bits) {
    if (std::pair<int, int>{tensor.device.device_type, tensor.device.device_id} != device)
        throw std::invalid_argument("Tensor must reside on the simulation's exact device");
    if (tensor.dtype.code != 2 || tensor.dtype.lanes != 1 || tensor.dtype.bits != bits ||
        (bits != 32 && bits != 64))
        throw std::invalid_argument("Expected matching float32 or float64 tensors");
    if (!tensor.data || !tensor.shape || tensor.ndim != static_cast<int>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), tensor.shape))
        throw std::invalid_argument("Tensor extent does not match the packed simulation");
    int64_t stride = 1;
    for (int i = tensor.ndim - 1; i >= 0; --i) {
        if (tensor.strides && tensor.shape[i] > 1 && tensor.strides[i] != stride)
            throw std::invalid_argument("Expected a contiguous tensor");
        stride *= tensor.shape[i];
    }
    auto ptr = reinterpret_cast<uintptr_t>(tensor.data);
    if (tensor.byte_offset > std::numeric_limits<uintptr_t>::max() - ptr ||
        (ptr + tensor.byte_offset) % (bits / 8) != 0)
        throw std::invalid_argument("Invalid tensor byte offset or alignment");
    return reinterpret_cast<void *>(ptr + tensor.byte_offset);
}

void evaluate_tensors(symmetrix::simulation::Session &session, py::capsule positions,
                      py::capsule energies, py::capsule forces) {
    ManagedTensor input(positions), energy(energies), force(forces);
    const auto device = session.dlpack_device();
    int bits = input.tensor().dtype.bits;
    auto x = validate_tensor(input.tensor(), device, {session.num_nodes(), 3}, bits);
    auto e = validate_tensor(energy.tensor(), device, {session.num_systems()}, bits);
    auto f = validate_tensor(force.tensor(), device, {session.num_nodes(), 3}, bits);
    // Producers synchronize before handing over their capsules. Native work
    // fences before releasing the capsules, including when evaluation fails.
    // Keep the GIL like the other Session bindings: preparing a different
    // packing mutates the same resident evaluator.
    if (bits == 32)
        session.evaluate_positions(static_cast<const float *>(x), static_cast<float *>(e),
                                   static_cast<float *>(f));
    else
        session.evaluate_positions(static_cast<const double *>(x), static_cast<double *>(e),
                                   static_cast<double *>(f));
}
} // namespace

void bind_simulation(py::module_ &m) {
    using namespace symmetrix::simulation;
    m.def("_next_neighbor_skin", &next_skin);
    py::class_<Session>(m, "_Simulation")
        .def(py::init<MACEKokkos<float> &, const std::vector<int> &,
                      const std::vector<std::int64_t> &, const std::vector<std::int64_t> &,
                      const Snapshot &, double, bool, bool>(),
             py::keep_alive<1, 2>(), py::arg("evaluator"), py::arg("types"), py::arg("offsets"),
             py::arg("ids"), py::arg("state"), py::arg("skin"), py::arg("evaluate_initial") = true,
             py::arg("adaptive") = false)
        .def("neighbor_stats", &Session::neighbor_stats)
        .def("snapshot", &Session::snapshot)
        .def("geometry", &Session::geometry)
        .def("evaluate", &Session::evaluate)
        .def("dlpack_device", &Session::dlpack_device)
        .def("evaluate_tensors", &evaluate_tensors);
}
