#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "jit_stage_cache.hpp"
#include "jit_stage_package_report.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

// Mirrors symmetrix.jit._json_value's acceptance rules (same conversion as
// the Task 4 codegen-core binding; kept in sync by the parity tests).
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

symmetrix::codegen::CacheKeyRequest cache_key_request_from_python(
    const std::string& source, const py::object& source_content_sha256,
    const py::object& abi, const py::object& build, const py::object& compiler,
    const py::object& cpu, const std::vector<std::string>& cxx_flags,
    const std::string& artifact_name)
{
    symmetrix::codegen::CacheKeyRequest request;
    request.source = source;
    if (!source_content_sha256.is_none())
        request.source_content_sha256 =
            source_content_sha256.cast<std::string>();
    request.abi = py_to_json(abi);
    request.build = py_to_json(build);
    request.compiler = py_to_json(compiler);
    request.cpu = py_to_json(cpu);
    request.cxx_flags = cxx_flags;
    request.artifact_name = artifact_name;
    return request;
}
py::object json_to_py(const nlohmann::json& value)
{
    switch (value.type()) {
        case nlohmann::json::value_t::null:
            return py::none();
        case nlohmann::json::value_t::boolean:
            return py::bool_(value.get<bool>());
        case nlohmann::json::value_t::number_integer:
            return py::int_(value.get<long long>());
        case nlohmann::json::value_t::number_unsigned:
            return py::int_(value.get<unsigned long long>());
        case nlohmann::json::value_t::number_float:
            return py::float_(value.get<double>());
        case nlohmann::json::value_t::string:
            return py::str(value.get_ref<const std::string&>());
        case nlohmann::json::value_t::array: {
            py::list result;
            for (const auto& element : value)
                result.append(json_to_py(element));
            return py::object(std::move(result));
        }
        case nlohmann::json::value_t::object: {
            py::dict result;
            for (auto iterator = value.begin(); iterator != value.end();
                 ++iterator)
                result[iterator.key().c_str()] = json_to_py(iterator.value());
            return py::object(std::move(result));
        }
        default:
            throw std::invalid_argument("unsupported JSON type");
    }
}

py::dict prepare_result_to_dict(symmetrix::stagecache::PrepareResult result)
{
    py::dict dict;
    dict["status"] = std::move(result.status);
    dict["cache_key"] = std::move(result.cache_key);
    dict["entry_path"] = result.entry_path
        ? py::cast(*result.entry_path)
        : py::none();
    dict["artifact_path"] = result.artifact_path
        ? py::cast(*result.artifact_path)
        : py::none();
    dict["manifest_path"] = result.manifest_path
        ? py::cast(*result.manifest_path)
        : py::none();
    dict["manifest"] = result.manifest.is_null()
        ? py::none()
        : json_to_py(result.manifest);
    py::list diagnostics;
    for (auto& item : result.diagnostics)
        diagnostics.append(std::move(item));
    dict["diagnostics"] = std::move(diagnostics);
    dict["reason"] = result.reason
        ? py::object(py::str(*result.reason))
        : py::object(py::none());
    return dict;
}

py::dict source_prepare_result_to_dict(
    symmetrix::stagecache::SourcePrepareResult result)
{
    py::dict dict;
    dict["status"] = std::move(result.status);
    dict["stage_key"] = result.identity.stage_key;
    dict["semantic_size"] = py::int_(result.identity.semantic_size);
    dict["full_sha256"] = result.identity.full_sha256;
    dict["entry_path"] = result.entry_path
        ? py::cast(*result.entry_path)
        : py::none();
    dict["artifact_path"] = result.artifact_path
        ? py::cast(*result.artifact_path)
        : py::none();
    dict["manifest_path"] = result.manifest_path
        ? py::cast(*result.manifest_path)
        : py::none();
    dict["manifest"] = result.manifest.is_null()
        ? py::none()
        : json_to_py(result.manifest);
    py::list diagnostics;
    for (auto& item : result.diagnostics)
        diagnostics.append(std::move(item));
    dict["diagnostics"] = std::move(diagnostics);
    dict["reason"] = result.reason
        ? py::object(py::str(*result.reason))
        : py::object(py::none());
    return dict;
}

py::dict quarantine_result_to_dict(
    symmetrix::stagecache::QuarantineResult result)
{
    py::dict dict;
    dict["quarantine_path"] = result.quarantine_path
        ? py::cast(*result.quarantine_path)
        : py::none();
    py::list diagnostics;
    for (auto& item : result.diagnostics)
        diagnostics.append(std::move(item));
    dict["diagnostics"] = std::move(diagnostics);
    return dict;
}

} // namespace

void bind_jit_stage_cache(py::module_& module)
{
    module.def("_stage_cache_information", [] {
        py::dict result;
        result["engine"] = "cpp-stage-cache";
        result["manifest_schema"] =
            std::string(symmetrix::codegen::manifest_schema);
        result["schema_version"] = symmetrix::codegen::schema_version;
        result["cache_schema"] = std::string(symmetrix::codegen::cache_schema);
        result["jit_generation_version"] =
            symmetrix::codegen::jit_generation_version;
        return result;
    });
    module.def("_stage_source_information", [] {
        py::dict result;
        result["manifest_format"] =
            std::string(symmetrix::stageidentity::source_manifest_format);
        result["metadata_symbol"] =
            std::string(symmetrix::stageidentity::metadata_symbol);
        result["metadata_begin"] =
            std::string(symmetrix::stageidentity::metadata_begin);
        result["metadata_end"] =
            std::string(symmetrix::stageidentity::metadata_end);
        result["target_host"] =
            std::string(symmetrix::stageidentity::target_host);
        result["target_device"] =
            std::string(symmetrix::stageidentity::target_device);
        return result;
    });
    module.def(
        "_stage_source_identity", [](const std::string& source) {
            const auto identity =
                symmetrix::stageidentity::source_identity(source);
            py::dict result;
            result["stage_key"] = identity.stage_key;
            result["semantic_size"] = py::int_(identity.semantic_size);
            result["full_sha256"] = identity.full_sha256;
            return result;
        },
        py::arg("source"));
    module.def(
        "_stage_source_semantic_source", [](const std::string& source) {
            return symmetrix::stageidentity::semantic_source(source);
        },
        py::arg("source"));
    module.def(
        "_stage_append_metadata",
        [](const std::string& source, const py::object& metadata,
           const std::string& target) {
            return symmetrix::stageidentity::append_stage_metadata(
                source, py_to_json(metadata), target);
        },
        py::arg("source"), py::arg("metadata"), py::arg("target"));
    module.def(
        "_stage_source_cache_prepare",
        [](const std::filesystem::path& cache_root, const std::string& source,
           const py::bytes& artifact_bytes, const std::string& artifact_name,
           const std::string& artifact_suffix,
           std::vector<std::string> compiler_command,
           std::vector<std::string> compiler_options,
           const std::string& compiler_label, const py::object& provenance,
           const std::string& source_name, double lock_timeout,
           double stale_lock_age, py::object expected_generation_version) {
            symmetrix::stagecache::SourcePrepareRequest request;
            request.cache_root = cache_root;
            request.source = source;
            request.artifact_bytes = artifact_bytes;
            request.artifact_name = artifact_name;
            request.artifact_suffix = artifact_suffix;
            request.compiler_command = std::move(compiler_command);
            request.compiler_options = std::move(compiler_options);
            request.compiler_label = compiler_label;
            request.provenance = py_to_json(provenance);
            request.source_name = source_name;
            request.lock_timeout = lock_timeout;
            request.stale_lock_age = stale_lock_age;
            if (!expected_generation_version.is_none())
                request.expected_generation_version =
                    expected_generation_version.cast<long long>();
            return source_prepare_result_to_dict(
                symmetrix::stagecache::source_cache_prepare(request));
        },
        py::arg("cache_root"), py::arg("source"), py::arg("artifact_bytes"),
        py::arg("artifact_name") = "stage_artifact",
        py::arg("artifact_suffix") = std::string(),
        py::arg("compiler_command") = std::vector<std::string>(),
        py::arg("compiler_options") = std::vector<std::string>(),
        py::arg("compiler_label") = "JIT",
        py::arg("provenance") = py::dict(),
        py::arg("source_name") = "plugin.cpp",
        py::arg("lock_timeout") = 120.0,
        py::arg("stale_lock_age") = 600.0,
        py::arg("expected_generation_version") = py::none());
    module.def(
        "_stage_source_entry_validate",
        [](const std::filesystem::path& entry_path,
           const std::string& expected_stage_key,
           const std::string& expected_target) {
            const auto local = symmetrix::stageidentity::validate_local_entry(
                entry_path, expected_stage_key, expected_target);
            py::dict result;
            result["stage_key"] = local.identity.stage_key;
            result["semantic_size"] = py::int_(local.identity.semantic_size);
            result["full_sha256"] = local.identity.full_sha256;
            result["manifest"] = json_to_py(local.manifest);
            result["source_path"] = py::cast(local.source_path);
            result["artifact_path"] = py::cast(local.artifact_path);
            return result;
        },
        py::arg("entry_path"),
        py::arg("expected_stage_key") = std::string(),
        py::arg("expected_target") = std::string());
    module.def(
        "_stage_installed_entry_validate",
        [](const std::filesystem::path& entry_path,
           const std::string& expected_stage_key,
           const std::string& expected_target) {
            const auto entry =
                symmetrix::stageidentity::validate_installed_entry(
                    entry_path, expected_stage_key, expected_target);
            py::dict result;
            result["stage_key"] = entry.identity.stage_key;
            result["semantic_size"] = py::int_(entry.identity.semantic_size);
            result["full_sha256"] = entry.identity.full_sha256;
            result["manifest"] = json_to_py(entry.manifest);
            result["artifact_path"] = py::cast(entry.artifact_path);
            result["manifest_path"] = py::cast(entry.manifest_path);
            return result;
        },
        py::arg("entry_path"),
        py::arg("expected_stage_key") = std::string(),
        py::arg("expected_target") = std::string());
    module.def(
        "_stage_package_report",
        [](const std::filesystem::path& root) {
            return json_to_py(
                symmetrix::stagepackage::stage_package_report(root));
        },
        py::arg("root"));
    module.def(
        "_stage_source_cache_probe",
        [](const std::filesystem::path& cache_root, const std::string& source,
           double lock_timeout, double stale_lock_age,
           py::object expected_generation_version,
           const std::string& expected_target) -> py::object {
            std::optional<long long> expected;
            if (!expected_generation_version.is_none())
                expected = expected_generation_version.cast<long long>();
            const auto result = symmetrix::stagecache::source_cache_probe(
                cache_root, source, lock_timeout, stale_lock_age, expected,
                expected_target);
            if (!result.has_value())
                return py::none();
            return source_prepare_result_to_dict(*result);
        },
        py::arg("cache_root"), py::arg("source"),
        py::arg("lock_timeout") = 120.0,
        py::arg("stale_lock_age") = 600.0,
        py::arg("expected_generation_version") = py::none(),
        py::arg("expected_target") = std::string());
    module.def(
        "_stage_cache_prepare",
        [](const std::filesystem::path& cache_root, const std::string& source,
           py::object source_content_sha256, py::object abi, py::object build,
           py::object compiler, py::object cpu,
           std::vector<std::string> cxx_flags, const std::string& artifact_name,
           const py::bytes& artifact_bytes,
           std::vector<std::string> compiler_command,
           std::vector<std::string> compiler_options,
           const std::string& compiler_label, double lock_timeout,
           double stale_lock_age, const std::string& source_name,
           py::object expected_generation_version) {
            symmetrix::stagecache::PrepareRequest request;
            request.cache_root = cache_root;
            request.key_request = cache_key_request_from_python(
                source, source_content_sha256, abi, build, compiler, cpu,
                cxx_flags, artifact_name);
            request.artifact_bytes = artifact_bytes;
            request.compiler_command = std::move(compiler_command);
            request.compiler_options = std::move(compiler_options);
            if (!expected_generation_version.is_none())
                request.expected_generation_version =
                    expected_generation_version.cast<long long>();
            request.compiler_label = compiler_label;
            request.source_name = source_name;
            request.lock_timeout = lock_timeout;
            request.stale_lock_age = stale_lock_age;
            return prepare_result_to_dict(
                symmetrix::stagecache::stage_cache_prepare(request));
        },
        py::arg("cache_root"), py::arg("source"),
        py::arg("source_content_sha256") = py::none(),
        py::arg("abi") = py::none(), py::arg("build") = py::none(),
        py::arg("compiler") = py::none(), py::arg("cpu") = py::none(),
        py::arg("cxx_flags") = std::vector<std::string>(),
        py::arg("artifact_name") = "execution_plugin",
        py::arg("artifact_bytes"), py::arg("compiler_command")
            = std::vector<std::string>(),
        py::arg("compiler_options") = std::vector<std::string>(),
        py::arg("compiler_label") = "JIT",
        py::arg("lock_timeout") = 120.0,
        py::arg("stale_lock_age") = 600.0,
        py::arg("source_name") = std::string("plugin.cpp"),
        py::arg("expected_generation_version") = py::none());
    module.def(
        "_stage_cache_quarantine",
        [](const std::filesystem::path& cache_root,
           const std::string& cache_key, py::dict expected_manifest,
           const std::string& reason, double lock_timeout,
           double stale_lock_age) {
            nlohmann::json manifest;
            for (const auto& item : expected_manifest) {
                if (!py::isinstance<py::str>(item.first))
                    throw py::type_error(
                        "value mapping keys must be strings");
                manifest[item.first.cast<std::string>()] =
                    py_to_json(item.second);
            }
            return quarantine_result_to_dict(
                symmetrix::stagecache::stage_cache_quarantine(
                    cache_root, cache_key, manifest, reason, lock_timeout,
                    stale_lock_age));
        },
        py::arg("cache_root"), py::arg("cache_key"),
        py::arg("expected_manifest"), py::arg("reason"),
        py::arg("lock_timeout") = 120.0,
        py::arg("stale_lock_age") = 600.0);
    module.def(
        "_stage_cache_rename_failure",
        [](int error) {
            const auto report =
                symmetrix::stagecache::rename_failure_report(error);
            py::dict dict;
            dict["kind"] = report.kind;
            dict["message"] = report.message;
            dict["lock_fallback_supported"] = report.lock_fallback_supported;
            return dict;
        },
        py::arg("error"));
    module.def(
        "_stage_cache_publication_action",
        [](const std::string& mode, bool lock_fallback_supported) {
            return symmetrix::stagecache::publication_action(
                mode, lock_fallback_supported);
        },
        py::arg("mode"), py::arg("lock_fallback_supported"));
    module.def(
        "_stage_cache_lock_probe",
        [](const std::filesystem::path& cache_root,
           const std::string& cache_key, double timeout, double stale_lock_age,
           double hold_seconds) {
            const auto result = symmetrix::stagecache::stage_cache_lock_probe(
                cache_root, cache_key, timeout, stale_lock_age, hold_seconds);
            py::dict dict;
            dict["acquired"] = result.acquired;
            dict["error"] = result.error;
            py::list diagnostics;
            for (const auto& item : result.diagnostics)
                diagnostics.append(item);
            dict["diagnostics"] = std::move(diagnostics);
            return dict;
        },
        py::arg("cache_root"), py::arg("cache_key"), py::arg("timeout"),
        py::arg("stale_lock_age") = 600.0, py::arg("hold_seconds") = 0.0);
}
