#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "foundation_pipeline_packet.hpp"
#include "jit_artifact_prepare.hpp"
#include "jit_host_policy.hpp"
#include "jit_mh0_stage_registry.hpp"
#include "jit_stage_bundle.hpp"

#include <exception>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

// Mirrors symmetrix.jit._json_value's acceptance rules (the same conversion
// the codegen-core and stage-cache bindings carry; kept in sync by the parity
// tests).
nlohmann::json py_to_json(const py::handle& obj)
{
    if (obj.is_none())
        return nlohmann::json();
    if (py::isinstance<py::bool_>(obj))
        return nlohmann::json(obj.cast<bool>());
    if (py::isinstance<py::int_>(obj)) {
        int overflow = 0;
        const long long signed_value =
            PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
        if (overflow == 0 && !PyErr_Occurred())
            return nlohmann::json(static_cast<long long>(signed_value));
        PyErr_Clear();
        const unsigned long long unsigned_value =
            PyLong_AsUnsignedLongLong(obj.ptr());
        if (!(unsigned_value == static_cast<unsigned long long>(-1)
              && PyErr_Occurred()))
            return nlohmann::json(unsigned_value);
        PyErr_Clear();
        throw py::value_error(
            "value contains an integer outside the 64-bit JSON range");
    }
    if (py::isinstance<py::float_>(obj)) {
        const double value = obj.cast<double>();
        if (!std::isfinite(value))
            throw py::value_error("value must not contain non-finite numbers");
        return nlohmann::json(value);
    }
    if (py::isinstance<py::str>(obj))
        return nlohmann::json(obj.cast<std::string>());
    const auto unsupported = [&obj] {
        return py::type_error(
            "value contains unsupported value "
            + std::string(py::str(py::type::of(obj).attr("__name__"))));
    };
    if (py::isinstance(obj, py::module_::import("os").attr("PathLike"))) {
        const py::object path = py::module_::import("os").attr("fspath")(obj);
        if (!py::isinstance<py::str>(path))
            throw unsupported();
        return nlohmann::json(path.cast<std::string>());
    }
    if (py::isinstance<py::dict>(obj)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : obj.cast<py::dict>()) {
            if (!py::isinstance<py::str>(item.first))
                throw py::type_error("value mapping keys must be strings");
            result[item.first.cast<std::string>()] = py_to_json(item.second);
        }
        return result;
    }
    if (py::isinstance<py::bytes>(obj) || py::isinstance<py::bytearray>(obj))
        throw unsupported();
    if (py::isinstance(
            obj, py::module_::import("collections.abc").attr("Sequence"))) {
        nlohmann::json result = nlohmann::json::array();
        for (const auto& item : obj)
            result.push_back(py_to_json(item));
        return result;
    }
    throw unsupported();
}

py::object json_to_python(const nlohmann::json& value)
{
    if (value.is_null())
        return py::none();
    if (value.is_boolean())
        return py::bool_(value.get<bool>());
    if (value.is_number_integer())
        return py::int_(value.get<long long>());
    if (value.is_number_unsigned())
        return py::int_(value.get<unsigned long long>());
    if (value.is_number_float())
        return py::float_(value.get<double>());
    if (value.is_string())
        return py::str(value.get_ref<const std::string&>());
    if (value.is_array()) {
        py::list items;
        for (const auto& item : value)
            items.append(json_to_python(item));
        return items;
    }
    py::dict mapping;
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator)
        mapping[py::str(iterator.key())] = json_to_python(iterator.value());
    return mapping;
}

py::dict prepare_result_to_dict(
    const symmetrix::artifactprepare::PrepareResult& result)
{
    py::dict dict;
    dict["status"] = result.status;
    dict["cache_key"] =
        result.cache_key.has_value() ? py::object(py::str(*result.cache_key))
                                     : py::none();
    dict["entry_path"] = result.entry_path.has_value()
        ? py::object(py::str(result.entry_path->string()))
        : py::none();
    dict["artifact_path"] = result.artifact_path.has_value()
        ? py::object(py::str(result.artifact_path->string()))
        : py::none();
    dict["manifest_path"] = result.manifest_path.has_value()
        ? py::object(py::str(result.manifest_path->string()))
        : py::none();
    dict["manifest"] =
        result.manifest.is_null() ? py::none() : json_to_python(result.manifest);
    py::list command;
    for (const auto& argument : result.command)
        command.append(argument);
    dict["command"] = std::move(command);
    py::list diagnostics;
    for (const auto& diagnostic : result.diagnostics)
        diagnostics.append(diagnostic);
    dict["diagnostics"] = std::move(diagnostics);
    dict["reason"] = result.reason.has_value()
        ? py::object(py::str(*result.reason))
        : py::none();
    return dict;
}

} // namespace

void bind_jit_prepare(py::module_& module)
{
    module.def(
        "_artifact_prepare",
        [](const std::filesystem::path& cache_root, const std::string& source,
           py::object abi, py::object build, const std::string& artifact_name,
           py::object source_content_sha256, const std::string& compile_kind,
           py::object cxx, py::object cpu, py::object cxx_flags,
           py::object cxx_command, py::object host_target,
           py::object host_flags, py::object host_policy,
           py::object compute_capability,
           py::object runtime_target, std::vector<std::string> nvrtc_options,
           py::object nvrtc_information, py::object expected_generation_version,
           double compile_timeout, double lock_timeout, double stale_lock_age,
           double probe_timeout, std::vector<std::string> hiprtc_options,
           py::object hiprtc_information) {
            symmetrix::artifactprepare::IdentityRequest request;
            request.cache_root = cache_root;
            request.source = source;
            request.abi = py_to_json(abi);
            request.build = py_to_json(build);
            request.artifact_name = artifact_name;
            if (!source_content_sha256.is_none())
                request.source_content_sha256 =
                    source_content_sha256.cast<std::string>();
            request.kind = compile_kind;
            if (!cxx.is_none())
                request.cxx = cxx.cast<std::string>();
            if (!cpu.is_none())
                request.cpu = py_to_json(cpu);
            if (!cxx_flags.is_none())
                request.cxx_flags = cxx_flags.cast<std::vector<std::string>>();
            if (!cxx_command.is_none())
                request.cxx_command =
                    cxx_command.cast<std::vector<std::string>>();
            if (!host_target.is_none())
                request.host_target = host_target.cast<std::string>();
            if (!host_flags.is_none())
                request.host_flags = host_flags.cast<std::string>();
            if (!host_policy.is_none())
                request.host_policy = py_to_json(host_policy);
            if (!compute_capability.is_none())
                request.compute_capability = py_to_json(compute_capability);
            if (!runtime_target.is_none())
                request.runtime_target = py_to_json(runtime_target);
            request.nvrtc_options = std::move(nvrtc_options);
            if (!nvrtc_information.is_none())
                request.nvrtc_information = py_to_json(nvrtc_information);
            request.hiprtc_options = std::move(hiprtc_options);
            if (!hiprtc_information.is_none())
                request.hiprtc_information = py_to_json(hiprtc_information);
            if (!expected_generation_version.is_none())
                request.expected_generation_version =
                    expected_generation_version.cast<long long>();
            request.compile_timeout = compile_timeout;
            request.lock_timeout = lock_timeout;
            request.stale_lock_age = stale_lock_age;
            request.probe_timeout = probe_timeout;
            // The engine spawns compilers and polls their output; hold no GIL
            // while another thread may need the interpreter.
            symmetrix::artifactprepare::PrepareResult prepared;
            std::exception_ptr failure;
            {
                py::gil_scoped_release release;
                try {
                    prepared =
                        symmetrix::artifactprepare::prepare_artifact_with_identity(
                            request);
                } catch (...) {
                    failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            return prepare_result_to_dict(prepared);
        },
        py::arg("cache_root"), py::arg("source"), py::arg("abi"),
        py::arg("build"), py::arg("artifact_name"),
        py::arg("source_content_sha256") = py::none(),
        py::arg("compile_kind") = std::string("host"),
        py::arg("cxx") = py::none(), py::arg("cpu") = py::none(),
        py::arg("cxx_flags") = py::none(), py::arg("cxx_command") = py::none(),
        py::arg("host_target") = py::none(), py::arg("host_flags") = py::none(),
        py::arg("host_policy") = py::none(),
        py::arg("compute_capability") = py::none(),
        py::arg("runtime_target") = py::none(),
        py::arg("nvrtc_options") = std::vector<std::string>(),
        py::arg("nvrtc_information") = py::none(),
        py::arg("expected_generation_version") = py::none(),
        py::arg("compile_timeout") = 600.0, py::arg("lock_timeout") = 120.0,
        py::arg("stale_lock_age") = 600.0, py::arg("probe_timeout") = 30.0,
        py::arg("hiprtc_options") = std::vector<std::string>(),
        py::arg("hiprtc_information") = py::none());

    module.def(
        "_host_prepare_identity",
        [](py::object build, py::object cxx, py::object cpu,
           py::object cxx_flags, py::object cxx_command,
           py::object host_target, py::object host_flags,
           double probe_timeout, py::object host_policy) {
            std::optional<std::string> selected_cxx;
            if (!cxx.is_none())
                selected_cxx = cxx.cast<std::string>();
            std::optional<nlohmann::json> selected_cpu;
            if (!cpu.is_none())
                selected_cpu = py_to_json(cpu);
            std::optional<std::vector<std::string>> selected_flags;
            if (!cxx_flags.is_none())
                selected_flags = cxx_flags.cast<std::vector<std::string>>();
            std::optional<std::string> selected_target;
            if (!host_target.is_none())
                selected_target = host_target.cast<std::string>();
            std::optional<std::string> selected_host_flags;
            if (!host_flags.is_none())
                selected_host_flags = host_flags.cast<std::string>();
            std::optional<nlohmann::json> selected_policy;
            if (!host_policy.is_none())
                selected_policy = py_to_json(host_policy);
            std::optional<std::vector<std::string>> selected_command;
            if (!cxx_command.is_none())
                selected_command =
                    cxx_command.cast<std::vector<std::string>>();
            const auto identity = symmetrix::artifactprepare::host_prepare_identity(
                selected_cxx, py_to_json(build), selected_cpu, selected_flags,
                selected_target, selected_host_flags, probe_timeout,
                selected_policy, selected_command);
            py::dict result;
            result["compiler"] = json_to_python(identity.compiler);
            result["cpu"] = json_to_python(identity.cpu);
            result["build"] = json_to_python(identity.build);
            result["flags"] = identity.flags;
            result["options"] = identity.options;
            result["command"] = identity.command;
            result["source_name"] = identity.source_name;
            result["compiler_label"] = identity.compiler_label;
            result["diagnostics"] = identity.diagnostics;
            return result;
        },
        py::arg("build"), py::arg("cxx") = py::none(),
        py::arg("cpu") = py::none(), py::arg("cxx_flags") = py::none(),
        py::arg("cxx_command") = py::none(),
        py::arg("host_target") = py::none(),
        py::arg("host_flags") = py::none(),
        py::arg("probe_timeout") = 30.0,
        py::arg("host_policy") = py::none());

    module.def(
        "_nvrtc_prepare_identity",
        [](py::object build, py::object compute_capability,
           py::object runtime_target, std::vector<std::string> nvrtc_options,
           py::object information) {
            std::optional<nlohmann::json> selected_runtime;
            if (!runtime_target.is_none())
                selected_runtime = py_to_json(runtime_target);
            std::optional<nlohmann::json> selected_information;
            if (!information.is_none())
                selected_information = py_to_json(information);
            const auto identity =
                symmetrix::artifactprepare::nvrtc_prepare_identity(
                    py_to_json(build), py_to_json(compute_capability),
                    selected_runtime, nvrtc_options, selected_information);
            py::dict result;
            result["target"] = json_to_python(identity.target);
            result["compiler"] = json_to_python(identity.compiler);
            result["build"] = json_to_python(identity.build);
            result["options"] = identity.options;
            result["command"] = identity.command;
            result["source_name"] = identity.source_name;
            result["artifact_suffix"] = identity.artifact_suffix;
            result["compiler_label"] = identity.compiler_label;
            result["architecture"] = identity.architecture;
            result["major"] = identity.major;
            result["minor"] = identity.minor;
            result["diagnostics"] = identity.diagnostics;
            return result;
        },
        py::arg("build"), py::arg("compute_capability"),
        py::arg("runtime_target") = py::none(),
        py::arg("nvrtc_options") = std::vector<std::string>(),
        py::arg("information") = py::none());

    module.def(
        "_host_jit_effective_target",
        [](std::vector<std::string> flags) {
            return symmetrix::hostpolicy::host_jit_effective_target(flags);
        },
        py::arg("flags"));

    module.def(
        "_host_policy_candidates",
        [](const py::object& target, const py::object& flags) {
            const std::optional<std::string> target_value =
                target.is_none() ? std::nullopt
                                 : std::optional<std::string>(
                                       target.cast<std::string>());
            const std::optional<std::string> flags_value =
                flags.is_none() ? std::nullopt
                                : std::optional<std::string>(
                                      flags.cast<std::string>());
            py::list candidates;
            for (const auto& candidate :
                 symmetrix::hostpolicy::host_policy_candidates(
                     target_value, flags_value)) {
                py::dict item;
                item["requested"] = candidate.requested;
                item["selected"] = candidate.selected;
                item["effective_target"] = candidate.effective_target;
                item["flags"] = candidate.flags;
                item["portability"] = candidate.portability;
                item["identity"] = json_to_python(candidate.identity());
                candidates.append(item);
            }
            return candidates;
        },
        py::arg("target") = py::none(), py::arg("flags") = py::none());

    module.def(
        "_host_policy_portability",
        [](const py::object& identity) {
            return symmetrix::hostpolicy::host_policy_portability(
                py_to_json(identity));
        },
        py::arg("identity"));

    module.def("_native_device_environment", [] {
        return json_to_python(
            symmetrix::artifactprepare::native_device_environment());
    });

    module.def("_stage_prepare_symbols", [](const py::object& object) {
        const auto value = py_to_json(object);
        symmetrix::stagebundle::StageSymbolRequest symbols;
        const auto text = [&value](const char* key) {
            return value.contains(key) && value.at(key).is_string()
                ? value.at(key).get<std::string>() : std::string();
        };
        symbols.pipeline = text("pipeline").empty() ? "mh1" : text("pipeline");
        symbols.stage = text("stage");
        symbols.kind = text("kind");
        symbols.direction = text("direction");
        symbols.variant = text("variant");
        symbols.artifact_id = text("artifact_id");
        symbols.stage_fingerprint = text("stage_fingerprint");
        symbols.target = text("target");
        symbols.layout = text("layout");
        symbols.abi = text("abi");
        symbols.launch_id = text("launch_id");
        symbols.profile = text("profile");
        symbols.sequence_version = text("sequence_version").empty()
            ? std::string(symmetrix::mh1_pipeline::mh1_pipeline_sequence_version)
            : text("sequence_version");
        if (value.contains("layer")) symbols.layer = value.at("layer").get<long long>();
        if (value.contains("stage_code")) symbols.stage_code = value.at("stage_code").get<long long>();
        if (value.contains("abi_version")) symbols.abi_version = value.at("abi_version").get<long long>();
        if (value.contains("entry_points"))
            symbols.entry_points = value.at("entry_points").get<std::vector<std::string>>();
        symbols.topology = value.value("topology", nlohmann::json::object());
        symbols.launch = value.value("launch", nlohmann::json::object());
        if (value.contains("precision") && value.at("precision").is_string()) {
            const auto precision = value.at("precision").get<std::string>();
            if (precision == "float32") {
                symbols.scalar_kind = 1u;
                symbols.scalar_size = 4u;
            } else if (precision == "float64") {
                symbols.scalar_kind = 2u;
                symbols.scalar_size = 8u;
            } else {
                throw std::invalid_argument(
                    "MH1 stage precision must be float32 or float64; got '"
                    + precision + "'");
            }
        }
        if (value.contains("compile_identity"))
            symbols.compile_identity = value.at("compile_identity");
        return symmetrix::stagebundle::stage_symbols_text(symbols);
    }, py::arg("request"));
    module.def("_stage_prepare_artifact_stages", [](const std::string& pipeline) {
        return symmetrix::stagebundle::artifact_stages(pipeline);
    }, py::arg("pipeline") = "mh1");
    module.def(
        "_foundation_pipeline_packet_layout",
        [](const unsigned int scalar_size) {
            const std::string text =
                symmetrix::foundation_pipeline::foundation_pipeline_packet_layout(
                    scalar_size).dump();
            return py::module_::import("json").attr("loads")(py::str(text));
        },
        py::arg("scalar_size") = 4u);
}

void bind_stage_scheduler(py::module_& module)
{
    module.def(
        "_prepare_stage_set",
        [](const py::object& resolution, const py::object& options) {
            // Convert under the GIL; compilation and worker joins release it.
            const nlohmann::json resolution_value = py_to_json(resolution);
            const nlohmann::json options_value = py_to_json(options);
            symmetrix::stagebundle::StageSetPrepareResult prepared;
            std::exception_ptr failure;
            {
                py::gil_scoped_release release;
                try {
                    prepared = symmetrix::stagebundle::prepare_stage_set(
                        symmetrix::stagebundle::stage_set_resolution_from_json(
                            resolution_value),
                        symmetrix::stagebundle::stage_prepare_options_from_json(
                            options_value));
                } catch (...) {
                    failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            const std::string text =
                symmetrix::stagebundle::stage_prepare_result_json(prepared).dump();
            return py::module_::import("json").attr("loads")(py::str(text));
        },
        py::arg("resolution"), py::arg("options"));
}
