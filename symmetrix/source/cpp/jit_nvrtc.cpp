#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <mutex>

#include "hip_target_capabilities.hpp"
#include "jit_nvrtc.hpp"
#include "jit_hiprtc.hpp"

namespace py = pybind11;

namespace {

std::mutex hiprtc_compile_mutex;

}  // namespace

void bind_jit_nvrtc(py::module_& module)
{
    module.def("_jit_nvrtc_information", [] {
        const auto information = symmetrix::execution::nvrtc_information();
        py::dict result;
        result["available"] = information.available;
        result["library"] = information.library;
        result["reason"] = information.reason;
        result["major"] = information.major;
        result["minor"] = information.minor;
        result["supported_architectures"] = information.supported_architectures;
        return result;
    });
    module.def(
        "_execution_compile_cuda_with_nvrtc",
        [] (const std::string& source, const std::vector<std::string>& options) {
            const auto compilation = [&] {
                py::gil_scoped_release release;
                return symmetrix::execution::compile_cuda_with_nvrtc(source, options);
            }();
            py::dict result;
            result["cubin"] = py::bytes(
                reinterpret_cast<const char*>(compilation.cubin.data()),
                compilation.cubin.size());
            result["log"] = compilation.log;
            result["major"] = compilation.major;
            result["minor"] = compilation.minor;
            return result;
        },
        py::arg("source"), py::arg("options"));
    module.def("_jit_hiprtc_information", [] {
        const auto information = symmetrix::execution::hiprtc_information();
        py::dict result;
        result["available"] = information.available;
        result["library"] = information.library;
        result["reason"] = information.reason;
        result["major"] = information.major;
        result["minor"] = information.minor;
        return result;
    });
    module.def(
        "_execution_compile_hip_with_hiprtc",
        [] (const std::string& source, const std::vector<std::string>& options) {
            const auto compilation = [&] {
                py::gil_scoped_release release;
                const std::scoped_lock lock(hiprtc_compile_mutex);
                return symmetrix::execution::compile_hip_with_hiprtc(source, options);
            }();
            py::dict result;
            result["code"] = py::bytes(
                reinterpret_cast<const char*>(compilation.code.data()),
                compilation.code.size());
            result["log"] = compilation.log;
            result["major"] = compilation.major;
            result["minor"] = compilation.minor;
            return result;
        },
        py::arg("source"), py::arg("options"));
    module.def(
        "_hsaco_register_spill_metrics",
        [] (const py::bytes& code) {
            const std::string_view view(code);
            std::vector<std::uint8_t> bytes(view.size());
            if (!view.empty())
                std::memcpy(bytes.data(), view.data(), view.size());
            const auto metrics =
                symmetrix::execution::hsaco_register_spill_metrics(bytes);
            py::dict result;
            result["max_vgpr_spill_count"] = metrics.max_vgpr_spill_count;
            result["max_private_segment_bytes"] =
                metrics.max_private_segment_bytes;
            return result;
        },
        py::arg("code"));
    module.def(
        "_relax_hip_launch_bounds",
        [] (const std::string& source) {
            return symmetrix::execution::relax_hip_launch_bounds(source);
        },
        py::arg("source"));
    module.def(
        "_hip_isa_l1_data_cache_bytes",
        [] (const std::string& base_isa) {
            return symmetrix::execution::hip_isa_l1_data_cache_bytes(base_isa);
        },
        py::arg("base_isa"));
    module.def(
        "_should_use_r1_packed_bp8",
        [] (const std::string& base_isa, std::size_t channels,
            std::size_t r1_paths) {
            return symmetrix::execution::should_use_r1_packed_bp8(
                base_isa, channels, r1_paths);
        },
        py::arg("base_isa"), py::arg("channels"), py::arg("r1_paths"));
}
