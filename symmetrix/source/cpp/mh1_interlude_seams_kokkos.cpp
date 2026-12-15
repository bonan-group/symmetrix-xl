#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <string>

#include "mh1_interlude_seams.hpp"

// Qualification surface for the MH1 interlude seams (M2 Task 2). The seams are
// Kokkos kernels called from the whole-module monolith, so this binding moves
// its inputs through the default execution space exactly the way the monolith
// does (`create_mirror_view_and_copy` from a host-backed unmanaged view) and
// mirrors the results back. Nothing here is reachable from an evaluator: the
// tests compare each seam against an independent NumPy reference.

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
using DoubleArray =
    py::array_t<double, py::array::c_style | py::array::forcecast>;

template <typename T>
Kokkos::View<const T*> device_vector(const std::string& label,
    py::array_t<T, py::array::c_style | py::array::forcecast>& array)
{
    return Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace(),
        Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            array.data(), static_cast<std::size_t>(array.size())),
        label);
}

template <typename T>
Kokkos::View<const T**, Kokkos::LayoutRight> device_matrix(
    const std::string& label,
    py::array_t<T, py::array::c_style | py::array::forcecast>& array,
    const std::size_t rows, const std::size_t columns)
{
    return Kokkos::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace(),
        Kokkos::View<const T**, Kokkos::LayoutRight, Kokkos::HostSpace,
            Kokkos::MemoryUnmanaged>(array.data(), rows, columns),
        label);
}

template <typename T>
py::array_t<T> to_numpy(const Kokkos::View<T*>& view)
{
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
    py::array_t<T> result(static_cast<py::ssize_t>(view.extent(0)));
    auto mutable_result = result.mutable_data();
    for (std::size_t index = 0; index < view.extent(0); ++index)
        mutable_result[index] = host(index);
    return result;
}

template <typename T>
py::array_t<T> to_numpy(
    const Kokkos::View<T**, Kokkos::LayoutRight>& view)
{
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
    const std::size_t rows = view.extent(0), columns = view.extent(1);
    py::array_t<T> result({static_cast<py::ssize_t>(rows),
        static_cast<py::ssize_t>(columns)});
    auto mutable_result = result.mutable_data();
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            mutable_result[row * columns + column] = host(row, column);
    return result;
}

// Shared shape check: `values` must be a rows x columns C-order block. The
// seam kernels index `node * extent(1) + k` unconditionally, so a ragged input
// would read past the node's row instead of failing.
void require_shape(const py::array& array, const std::size_t rows,
    const std::size_t columns, const char* name)
{
    if (static_cast<std::size_t>(array.size()) != rows * columns
        || array.ndim() != 2
        || static_cast<std::size_t>(array.shape(0)) != rows
        || static_cast<std::size_t>(array.shape(1)) != columns)
        throw py::value_error(
            std::string("'") + name + "' must be a " + std::to_string(rows)
            + "x" + std::to_string(columns) + " C-order array");
}

// The embedding seam is the one interlude the Python/device walk still calls,
// so it must preserve the pipeline scalar instead of force-casting to float:
// an FP64 walk hands in a double attribute block and reads back a double one.
// The caller chooses the instantiation by the array's dtype; every other
// dtype is refused (no silent quantization at the seam).
template <typename Scalar>
py::object embedding_attributes(IntArray& node_types, IntArray& model_indices,
    py::array& attrs)
{
    const auto num_nodes = static_cast<std::size_t>(attrs.shape(0));
    const auto num_elements = static_cast<std::size_t>(attrs.shape(1));
    if (static_cast<std::size_t>(node_types.size()) != num_nodes)
        throw py::value_error(
            "'node_types' must have one entry per attribute row");
    auto typed = attrs.cast<py::array_t<Scalar,
        py::array::c_style | py::array::forcecast>>();
    auto device_types = device_vector<int>("mh1 seam node types", node_types);
    auto device_indices = device_vector<int>("mh1 seam model indices",
        model_indices);
    auto device_attrs = device_matrix<Scalar>("mh1 seam attrs", typed,
        num_nodes, num_elements);
    Kokkos::View<Scalar**, Kokkos::LayoutRight> device_attrs_result(
        "mh1 seam attrs result", num_nodes, num_elements);
    Kokkos::View<int*> device_elements("mh1 seam product elements", num_nodes);
    Kokkos::deep_copy(device_attrs_result, device_attrs);
    symmetrix::mh1_pipeline::mh1_seam_embedding_attributes<Scalar>(
        static_cast<int>(num_nodes), device_types, device_indices,
        device_attrs_result, device_elements);
    return py::make_tuple(to_numpy(device_attrs_result),
        to_numpy(device_elements));
}

} // namespace

void bind_mh1_interlude_seams_kokkos(py::module_& module)
{
    // One-hot node attributes and the product-element map. `attrs` arrives
    // zero-filled because the monolith's `ordered_kokkos_deep_copy(attrs, 0)`
    // stays at the call site; both outputs are returned.
    module.def(
        "_mh1_seam_embedding_attributes",
        [](IntArray node_types, IntArray model_indices, py::array attrs) {
            if (attrs.ndim() != 2)
                throw py::value_error("'attrs' must be a 2-D C-order array");
            const auto dtype = attrs.dtype();
            if (dtype.is(py::dtype::of<float>()))
                return embedding_attributes<float>(
                    node_types, model_indices, attrs);
            if (dtype.is(py::dtype::of<double>()))
                return embedding_attributes<double>(
                    node_types, model_indices, attrs);
            throw py::type_error(
                "'attrs' must be float32 or float64");
        },
        py::arg("node_types"), py::arg("model_indices"), py::arg("attrs"));
    // Per-edge raw density and its tanh-square basis.
    module.def(
        "_mh1_seam_density_transform",
        [](FloatArray density_matrix) {
            const auto edges = static_cast<std::size_t>(density_matrix.shape(0));
            auto device_matrix_in = device_matrix<float>(
                "mh1 seam density matrix", density_matrix, edges, 1);
            Kokkos::View<float*> device_raw("mh1 seam density raw", edges);
            Kokkos::View<float*> device_base("mh1 seam density base", edges);
            symmetrix::mh1_pipeline::mh1_seam_density_transform<float>(
                static_cast<int>(edges), device_matrix_in, device_raw,
                device_base);
            return py::make_tuple(to_numpy(device_raw), to_numpy(device_base));
        },
        py::arg("density_matrix"));
    // Per-node gather of the edge basis over each node's offset span.
    module.def(
        "_mh1_seam_density_gather",
        [](IntArray local_offsets, FloatArray density_base,
           FloatArray local_cutoffs, const bool embed_cutoff) {
            const auto num_nodes =
                static_cast<std::size_t>(local_offsets.size()) - 1;
            auto device_offsets = device_vector<int>("mh1 seam local offsets",
                local_offsets);
            auto device_base = device_vector<float>("mh1 seam density base",
                density_base);
            auto device_cutoffs = device_vector<float>("mh1 seam local cutoffs",
                local_cutoffs);
            Kokkos::View<float*> device_densities("mh1 seam densities",
                num_nodes);
            symmetrix::mh1_pipeline::mh1_seam_density_gather<float>(
                static_cast<int>(num_nodes), device_offsets, device_base,
                device_cutoffs, embed_cutoff, device_densities);
            return to_numpy(device_densities);
        },
        py::arg("local_offsets"), py::arg("density_base"),
        py::arg("local_cutoffs"), py::arg("embed_cutoff"));
    // Node-program normalization over the retained pre-gate width.
    module.def(
        "_mh1_seam_node_program_normalization",
        [](FloatArray linear_value, FloatArray residual, FloatArray densities,
           const float alpha, const float beta) {
            const auto num_nodes = static_cast<std::size_t>(densities.size());
            const auto width = num_nodes == 0
                ? 0
                : static_cast<std::size_t>(linear_value.size()) / num_nodes;
            require_shape(linear_value, num_nodes, width, "linear_value");
            require_shape(residual, num_nodes, width, "residual");
            auto device_linear = device_matrix<float>("mh1 seam linear value",
                linear_value, num_nodes, width);
            auto device_residual = device_matrix<float>("mh1 seam residual",
                residual, num_nodes, width);
            auto device_densities = device_vector<float>("mh1 seam densities",
                densities);
            Kokkos::View<float**, Kokkos::LayoutRight> device_pre_gate(
                "mh1 seam pre gate", num_nodes, width);
            symmetrix::mh1_pipeline::mh1_seam_node_program_normalization<float>(
                device_linear, device_residual, device_densities, alpha, beta,
                device_pre_gate);
            return to_numpy(device_pre_gate);
        },
        py::arg("linear_value"), py::arg("residual"), py::arg("densities"),
        py::arg("alpha"), py::arg("beta"));
    // Readout accumulation: model-precision contribution into the double
    // node-energy accumulator, the seam's own mixed-precision signature.
    module.def(
        "_mh1_seam_readout_accumulate",
        [](FloatArray contribution, DoubleArray energies) {
            const auto num_nodes = static_cast<std::size_t>(contribution.size());
            if (static_cast<std::size_t>(energies.size()) != num_nodes)
                throw py::value_error(
                    "'energies' must have one entry per contribution");
            auto device_contribution = device_vector<float>(
                "mh1 seam readout contribution", contribution);
            auto device_energies = device_vector<double>("mh1 seam energies",
                energies);
            Kokkos::View<double*> device_energies_result("mh1 seam energies "
                "result", num_nodes);
            Kokkos::deep_copy(device_energies_result, device_energies);
            symmetrix::mh1_pipeline::mh1_seam_readout_accumulate<float, double>(
                static_cast<int>(num_nodes), device_contribution,
                device_energies_result);
            return to_numpy(device_energies_result);
        },
        py::arg("contribution"), py::arg("energies"));
}
