#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "jit_bundle_lookup.hpp"
#include "jit_mh0_stage_registry.hpp"
#include "jit_mh1_stage_projector.hpp"
#include "jit_stage_bundle.hpp"

#include <exception>
#include <memory>

namespace py = pybind11;

namespace {

nlohmann::json py_to_json(const py::handle& obj)
{
    if (obj.is_none()) return nlohmann::json();
    if (py::isinstance<py::bool_>(obj)) return nlohmann::json(obj.cast<bool>());
    if (py::isinstance<py::int_>(obj)) return nlohmann::json(obj.cast<long long>());
    if (py::isinstance<py::float_>(obj)) return nlohmann::json(obj.cast<double>());
    if (py::isinstance<py::str>(obj)) return nlohmann::json(obj.cast<std::string>());
    if (py::isinstance<py::dict>(obj)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : obj.cast<py::dict>())
            result[py::str(item.first).cast<std::string>()] = py_to_json(item.second);
        return result;
    }
    if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj)) {
        nlohmann::json result = nlohmann::json::array();
        for (const auto& item : obj) result.push_back(py_to_json(item));
        return result;
    }
    throw py::type_error("stage-set values take JSON-compatible values only");
}

} // namespace

void bind_mh1_stage_projector(py::module_& module)
{
    module.def("_resolve_mh1_stage_set",
        [](const py::object& model, const py::object& policy) {
            auto borrowed = std::make_shared<const nlohmann::json>(
                py_to_json(model));
            const auto parsed =
                symmetrix::mh0::stage_set_policy_from_json(py_to_json(policy));
            const auto resolution =
                symmetrix::mh1::resolve_mh1_stage_set(borrowed, parsed);
            const std::string text =
                symmetrix::mh1::resolution_json(resolution).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("model"), py::arg("policy"));
    module.def("_mh1_stage_projection_topology",
        [](const std::string& stage, const py::object& packet) {
            const std::string text =
                symmetrix::mh1::projected_stage_topology_json(
                    stage, py_to_json(packet)).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("stage"), py::arg("packet"));
    module.def("_retarget_mh1_stage_set",
        [](const py::object& resolution, const py::object& policy) {
            const auto parsed = symmetrix::stagebundle::
                stage_set_resolution_from_json(py_to_json(resolution));
            const auto target_policy =
                symmetrix::mh0::stage_set_policy_from_json(py_to_json(policy));
            const auto retargeted =
                symmetrix::mh1::retarget_mh1_stage_set(parsed, target_policy);
            const std::string text =
                symmetrix::mh1::resolution_json(retargeted).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("resolution"), py::arg("policy"));
}

void bind_jit_bundle_lookup(py::module_& module)
{
    module.def("_resolve_mh0_stage_set",
        [](const py::object& model, const py::object& policy) {
            auto borrowed = std::make_shared<const nlohmann::json>(
                py_to_json(model));
            const auto parsed =
                symmetrix::mh0::stage_set_policy_from_json(py_to_json(policy));
            const auto resolution =
                symmetrix::mh0::resolve_mh0_stage_set(borrowed, parsed);
            const std::string text =
                symmetrix::mh0::resolution_json(resolution).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("model"), py::arg("policy"));
    module.def("_retarget_mh0_stage_set",
        [](const py::object& resolution, const py::object& policy) {
            const auto parsed = symmetrix::stagebundle::
                stage_set_resolution_from_json(py_to_json(resolution));
            const auto target_policy =
                symmetrix::mh0::stage_set_policy_from_json(py_to_json(policy));
            const auto retargeted =
                symmetrix::mh0::retarget_mh0_stage_set(parsed, target_policy);
            const std::string text =
                symmetrix::mh0::resolution_json(retargeted).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("resolution"), py::arg("policy"));
    module.def("_resolve_stage_set",
        [](const py::object& resolution, const py::object& options) {
            const auto parsed = symmetrix::stagebundle::
                stage_set_resolution_from_json(py_to_json(resolution));
            const auto parsed_options = symmetrix::stagebundle::
                stage_prepare_options_from_json(py_to_json(options));
            symmetrix::stagebundle::StageSetPrepareResult result;
            std::exception_ptr failure;
            {
                py::gil_scoped_release release;
                try {
                    result = symmetrix::jitbundle::resolve_source_keyed_stage_set(
                        parsed, parsed_options);
                } catch (...) {
                    failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            const std::string text =
                symmetrix::stagebundle::stage_prepare_result_json(result).dump();
            return py::module_::import("json").attr("loads")(text);
        },
        py::arg("resolution"), py::arg("options"));
    module.def("_admit_mh0_registry_row",
        [](const py::object& row, const py::object& policy) {
            symmetrix::mh0::admit_native_registry_row(
                py_to_json(row),
                symmetrix::mh0::stage_set_policy_from_json(py_to_json(policy)));
        },
        py::arg("row"), py::arg("policy"));
    module.def("_admit_mh0_stage_cache_entry",
        [](const py::object& stage, const py::object& manifest,
           const std::string& entry_path) {
            symmetrix::mh0::ResolvedStage resolved;
            const auto value = py_to_json(stage);
            resolved.spec.name = value.value("stage", std::string());
            resolved.variant = value.value("variant", std::string());
            resolved.access = value.value("access", std::string());
            resolved.access_sha256 =
                value.value("access_sha256", std::string());
            resolved.model_sha256 = value.value("model_sha256", std::string());
            resolved.model_file_sha256 =
                value.value("model_file_sha256", std::string());
            resolved.identity.stage_key =
                value.value("stage_key", std::string());
            resolved.identity.semantic_size =
                value.value("semantic_size", std::uint64_t{0});
            resolved.identity.full_sha256 =
                value.value("full_sha256", std::string());
            const auto admitted = symmetrix::mh0::admit_stage_cache_entry(
                resolved, py_to_json(manifest), entry_path);
            py::dict result;
            result["stage_key"] = admitted.stage.identity.stage_key;
            result["access"] = admitted.stage.access;
            result["access_sha256"] = admitted.stage.access_sha256;
            result["artifact_sha256"] = admitted.artifact_sha256;
            result["artifact_size"] = admitted.artifact_size;
            return result;
        },
        py::arg("stage"), py::arg("manifest"), py::arg("entry_path") = "");
    module.def("_user_cache_root_from_environment", [] {
        return symmetrix::jitbundle::user_cache_root_from_environment();
    });
    module.def("_compile_policy_from_literal", [](const std::string& text) -> py::object {
        std::string policy;
        if (!symmetrix::jitbundle::compile_policy_from_literal(text, policy)) return py::none();
        return py::str(policy);
    });
    module.def("_package_bundle_roots_from_environment", [] {
        std::vector<std::string> roots;
        for (const auto& root : symmetrix::jitbundle::package_roots_from_environment())
            roots.push_back(root.string());
        return roots;
    });
}
