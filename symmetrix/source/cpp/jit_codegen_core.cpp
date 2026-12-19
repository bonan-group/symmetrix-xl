#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

// Generic-core bindings plus the host-side stage renderers: canonical JSON,
// SHA-256 identities, cache-key derivation, the manifest schema, and the
// foundation/MH1 stage source renderers that publish through the same core.
#include "jit_codegen_core.hpp"
#include "jit_codegen_r1_device.hpp"
#include "jit_codegen_operator_r0.hpp"
#include "jit_stage_render_common.hpp"
#include "jit_stage_render_m.hpp"
#include "jit_stage_render_r0.hpp"
#include "jit_stage_render_readout.hpp"
#include "jit_stage_render_r1.hpp"
#include "mh1_pipeline_packet.hpp"
#include "foundation_launch_policy.hpp"
#include "mh1_pipeline_sequence.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

// Python-value -> JSON conversion mirroring symmetrix.jit._json_value's
// acceptance order: None, bool (before int), 64-bit int, finite float, str,
// os.PathLike via os.fspath (which must yield str), Mapping with string
// keys, then every collections.abc.Sequence except str/bytes/bytearray
// (list, tuple, range, registered Sequences). Anything else — bytes,
// bytearray, sets, arbitrary objects — is a TypeError carrying the type
// name, exactly where Python's _json_value/json.dumps reject it.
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
    // PathLike precedes Mapping/Sequence, as in _json_value. os.fspath must
    // return str: a bytes result is rejected here, matching json.dumps.
    if (py::isinstance(obj, py::module_::import("os").attr("PathLike"))) {
        const py::object path =
            py::module_::import("os").attr("fspath")(obj);
        if (!py::isinstance<py::str>(path)) {
            throw py::type_error(
                "value contains unsupported value "
                + std::string(
                    py::str(py::type::of(path).attr("__name__"))));
        }
        return nlohmann::json(path.cast<std::string>());
    }
    if (py::isinstance<py::dict>(obj)) {
        nlohmann::json result = nlohmann::json::object();
        for (const auto& item : obj.cast<py::dict>()) {
            const py::handle key = item.first;
            if (!py::isinstance<py::str>(key))
                throw py::type_error("value mapping keys must be strings");
            result[key.cast<std::string>()] = py_to_json(item.second);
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
            return py::str(value.get<std::string>());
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

py::dict json_to_dict(const nlohmann::json& value)
{
    auto result = json_to_py(value);
    if (!py::isinstance<py::dict>(result))
        throw std::invalid_argument("expected a JSON object");
    return result.cast<py::dict>();
}

symmetrix::codegen::R1CudaDeviceOptions r1_cuda_options(
    const py::object& artifact_id, const std::string& precision,
    const std::string& edge_strategy, const py::object& subgroup_width,
    const long long edge_threads, const long long persistent_blocks,
    const long long reverse_edge_tile)
{
    symmetrix::codegen::R1CudaDeviceOptions options;
    if (!artifact_id.is_none())
        options.artifact_id = artifact_id.cast<std::string>();
    options.precision = precision;
    options.edge_strategy = edge_strategy;
    if (subgroup_width.is_none())
        options.edge_logical_subgroup_width.reset();
    else
        options.edge_logical_subgroup_width = subgroup_width.cast<long long>();
    options.edge_threads_per_block = edge_threads;
    options.persistent_blocks_per_compute_unit = persistent_blocks;
    options.reverse_edge_tile = reverse_edge_tile;
    return options;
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
// Python repr text of a numeric literal (int and float render distinctly:
// 1 vs 1.0), used by the byte-parity float-literal helpers.
std::string py_repr_text(const py::object& value)
{
    return py::repr(value).cast<std::string>();
}

} // namespace

void bind_jit_codegen_core(py::module_& module)
{
    module.def("_codegen_core_information", [] {
        py::dict result;
        result["cache_schema"] =
            std::string(symmetrix::codegen::cache_schema);
        result["manifest_schema"] =
            std::string(symmetrix::codegen::manifest_schema);
        result["schema_version"] = symmetrix::codegen::schema_version;
        result["jit_generation_version"] =
            symmetrix::codegen::jit_generation_version;
        py::list manifest_fields;
        for (const auto field : symmetrix::codegen::manifest_fields)
            manifest_fields.append(std::string(field));
        py::list key_input_fields;
        for (const auto field : symmetrix::codegen::key_input_fields)
            key_input_fields.append(std::string(field));
        result["manifest_fields"] = manifest_fields;
        result["key_input_fields"] = key_input_fields;
        return result;
    });
    module.def(
        "_codegen_canonical_json",
        [](const py::object& value) {
            return symmetrix::codegen::canonical_json(py_to_json(value));
        },
        py::arg("value"));
    module.def(
        "_codegen_canonical_json_reference",
        [](const py::object& value) {
            return symmetrix::codegen::canonical_json_reference(
                py_to_json(value));
        },
        py::arg("value"));
    module.def(
        "_native_render_r0_device_module",
        [](const py::object& contract, const std::string& precision,
           const std::string& target, const std::string& artifact_id,
           const std::string& geometry_mode, const std::string& density_mode,
           const std::string& prepared_schedule, const long long channel_tile,
           const std::string& abi_header) {
            symmetrix::codegen::R0OperatorOptions options;
            options.precision = precision;
            options.target = target;
            options.artifact_id = artifact_id;
            options.geometry_mode = geometry_mode;
            options.density_mode = density_mode;
            options.prepared_schedule = prepared_schedule;
            options.channel_tile = channel_tile;
            return symmetrix::codegen::render_r0_device_module(
                       py_to_json(contract), options, abi_header)
                .source;
        },
        py::arg("contract"), py::arg("precision"), py::arg("target"),
        py::arg("artifact_id"), py::arg("geometry_mode"),
        py::arg("density_mode"), py::arg("prepared_schedule"),
        py::arg("channel_tile"), py::arg("abi_header"));
    module.def(
        "_native_r1_cuda_metadata",
        [](const py::object& contract, const long long compute_capability,
           const py::object& artifact_id, const std::string& precision,
           const std::string& edge_strategy, const py::object& subgroup_width,
           const long long edge_threads, const long long persistent_blocks,
           const long long reverse_edge_tile) {
            return json_to_dict(symmetrix::codegen::r1_cuda_plugin_metadata(
                py_to_json(contract), compute_capability,
                r1_cuda_options(
                    artifact_id, precision, edge_strategy, subgroup_width,
                    edge_threads, persistent_blocks, reverse_edge_tile)));
        },
        py::arg("contract"), py::arg("compute_capability"),
        py::arg("artifact_id"), py::arg("precision"),
        py::arg("edge_strategy"), py::arg("subgroup_width"),
        py::arg("edge_threads"), py::arg("persistent_blocks"),
        py::arg("reverse_edge_tile"));
    module.def(
        "_native_render_r1_cuda_plugin",
        [](const py::object& contract, const long long compute_capability,
           const py::object& artifact_id, const std::string& precision,
           const std::string& edge_strategy, const py::object& subgroup_width,
           const long long edge_threads, const long long persistent_blocks,
           const long long reverse_edge_tile,
           const std::string& abi_header) {
            return symmetrix::codegen::render_r1_cuda_plugin(
                py_to_json(contract), compute_capability,
                r1_cuda_options(
                    artifact_id, precision, edge_strategy, subgroup_width,
                    edge_threads, persistent_blocks, reverse_edge_tile),
                abi_header);
        },
        py::arg("contract"), py::arg("compute_capability"),
        py::arg("artifact_id"), py::arg("precision"),
        py::arg("edge_strategy"), py::arg("subgroup_width"),
        py::arg("edge_threads"), py::arg("persistent_blocks"),
        py::arg("reverse_edge_tile"), py::arg("abi_header"));
    module.def(
        "_native_render_r1_cuda_module",
        [](const py::object& contract, const long long compute_capability,
           const py::object& artifact_id, const std::string& precision,
           const std::string& edge_strategy, const py::object& subgroup_width,
           const long long edge_threads, const long long persistent_blocks,
           const long long reverse_edge_tile,
           const std::string& abi_header) {
            return symmetrix::codegen::render_r1_cuda_module(
                py_to_json(contract), compute_capability,
                r1_cuda_options(
                    artifact_id, precision, edge_strategy, subgroup_width,
                    edge_threads, persistent_blocks, reverse_edge_tile),
                abi_header);
        },
        py::arg("contract"), py::arg("compute_capability"),
        py::arg("artifact_id"), py::arg("precision"),
        py::arg("edge_strategy"), py::arg("subgroup_width"),
        py::arg("edge_threads"), py::arg("persistent_blocks"),
        py::arg("reverse_edge_tile"), py::arg("abi_header"));
    // Host-side stage renderers: the foundation nine-stage bodies and the MH1
    // sequence-v3 bodies, plus the renderable-stage table the Python
    // registry reads instead of restating which stages have renderers.
    module.def(
        "_render_stage_source",
        [](const std::string& kind, const std::string& variant,
           const py::object& build_request, const std::string& target,
           const long long edge_tile, const unsigned int scalar_kind,
           const unsigned int scalar_size) {
            return symmetrix::render::render_stage_source(
                kind, variant, py_to_json(build_request), target, edge_tile,
                scalar_kind, scalar_size);
        },
        py::arg("kind"), py::arg("variant"), py::arg("build_request"),
        py::arg("target") = std::string("sm_120"),
        py::arg("edge_tile") = 64LL, py::arg("scalar_kind") = 1u,
        py::arg("scalar_size") = 4u);
    // The adaptive-angular threshold override a foundation stage module
    // loaded now would freeze: None (the descriptor's value), a nonnegative
    // node count, or a named refusal for an invalid spelling.
    module.def(
        "_foundation_angular_group_threshold_override",
        []() -> py::object {
            const auto override =
                symmetrix::execution::
                    foundation_angular_group_threshold_override("load");
            if (!override.has_value())
                return py::none();
            return py::int_(*override);
        });
    module.def(
        "_render_mh1_stage_source",
        [](const std::string& stage, const std::string& variant,
           const py::object& build_request, const std::string& target,
           const std::string& precision) {
            return symmetrix::render::render_mh1_stage_source(
                stage, variant, py_to_json(build_request), target, precision);
        },
        py::arg("stage"), py::arg("variant"), py::arg("build_request"),
        py::arg("target") = std::string("sm_120"),
        py::arg("precision") = std::string("float32"));
    module.def(
        "_mh1_stage_renderer_information",
        [] {
            py::dict result;
            py::list renderable;
            for (const auto& stage : symmetrix::render::mh1_renderable_stages())
                renderable.append(stage);
            result["renderable"] = renderable;
            py::list artifact_stages;
            for (const auto* slot :
                symmetrix::mh1_pipeline::mh1_pipeline_artifact_stages())
                artifact_stages.append(std::string(slot->name));
            result["artifact_stages"] = artifact_stages;
            result["layer_count"] =
                symmetrix::mh1_pipeline::mh1_pipeline_layer_count;
            return result;
        });
    module.def("_mh1_pipeline_sequence", [](std::size_t layers) {
        return symmetrix::mh1_pipeline::mh1_pipeline_sequence_manifest(layers).dump();
    }, py::arg("layers") = 2);
    module.def("_mh1_pipeline_stage_kind", [](const std::string& name) {
        symmetrix::mh1_pipeline::Mh1StageKind kind{};
        if (!symmetrix::mh1_pipeline::mh1_stage_kind_from_name(name, kind))
            throw py::value_error(
                "MH1 stage kind '" + name + "' is outside the closed "
                "vocabulary");
        return std::string(symmetrix::mh1_pipeline::mh1_stage_kind_name(kind));
    }, py::arg("name"));
    module.def(
        "_render_pipeline_addressing",
        [](const std::string& target, const py::object& channels) {
            std::optional<long long> width;
            if (!channels.is_none())
                width = channels.cast<long long>();
            return symmetrix::render::render_pipeline_addressing(
                target, width);
        },
        py::arg("target"), py::arg("channels") = py::none());
    module.def(
        "_codegen_c_string",
        [](const std::string& value) {
            return symmetrix::codegen::c_string(value);
        },
        py::arg("value"));
    module.def(
        "_codegen_c_float",
        [](double value) { return symmetrix::codegen::c_float(value); },
        py::arg("value"));
    module.def(
        "_codegen_key_inputs",
        [](const std::string& source, py::object source_content_sha256,
           py::object abi, py::object build, py::object compiler,
           py::object cpu, std::vector<std::string> cxx_flags,
           std::string artifact_name) {
            return json_to_dict(symmetrix::codegen::build_key_inputs(
                cache_key_request_from_python(
                    source, source_content_sha256, abi, build, compiler, cpu,
                    cxx_flags, artifact_name)));
        },
        py::arg("source"), py::arg("source_content_sha256") = py::none(),
        py::arg("abi") = py::none(), py::arg("build") = py::none(),
        py::arg("compiler") = py::none(), py::arg("cpu") = py::none(),
        py::arg("cxx_flags") = std::vector<std::string>(),
        py::arg("artifact_name") = "execution_plugin");
    module.def(
        "_codegen_cache_key",
        [](const std::string& source, py::object source_content_sha256,
           py::object abi, py::object build, py::object compiler,
           py::object cpu, std::vector<std::string> cxx_flags,
           std::string artifact_name) {
            return symmetrix::codegen::jit_cache_key(
                cache_key_request_from_python(
                    source, source_content_sha256, abi, build, compiler, cpu,
                    cxx_flags, artifact_name));
        },
        py::arg("source"), py::arg("source_content_sha256") = py::none(),
        py::arg("abi") = py::none(), py::arg("build") = py::none(),
        py::arg("compiler") = py::none(), py::arg("cpu") = py::none(),
        py::arg("cxx_flags") = std::vector<std::string>(),
        py::arg("artifact_name") = "execution_plugin");
    module.def(
        "_codegen_build_manifest",
        [](py::object key_inputs, const std::string& cache_key,
           py::object publication_id, const std::string& source_name,
           const std::string& artifact_name,
           const std::string& artifact_sha256, long long artifact_size,
           std::vector<std::string> compiler_command,
           std::vector<std::string> compiler_options) {
            symmetrix::codegen::ManifestRequest request;
            request.key_inputs = py_to_json(key_inputs);
            request.cache_key = cache_key;
            request.publication_id = publication_id.is_none()
                ? symmetrix::codegen::generate_publication_id()
                : publication_id.cast<std::string>();
            request.source_name = source_name;
            request.artifact_name = artifact_name;
            request.artifact_sha256 = artifact_sha256;
            request.artifact_size = artifact_size;
            request.compiler_command = std::move(compiler_command);
            request.compiler_options = std::move(compiler_options);
            return json_to_dict(symmetrix::codegen::build_manifest(request));
        },
        py::arg("key_inputs"), py::arg("cache_key"),
        py::arg("publication_id") = py::none(), py::arg("source_name"),
        py::arg("artifact_name"), py::arg("artifact_sha256"),
        py::arg("artifact_size"), py::arg("compiler_command"),
        py::arg("compiler_options"));
    module.def(
        "_codegen_validate_manifest",
        [](const std::filesystem::path& entry, py::object expected_key,
           py::object expected_inputs) {
            std::optional<std::string> key;
            if (!expected_key.is_none())
                key = expected_key.cast<std::string>();
            std::optional<nlohmann::json> inputs;
            if (!expected_inputs.is_none())
                inputs = py_to_json(expected_inputs);
            return json_to_dict(
                symmetrix::codegen::validate_manifest(entry, key, inputs));
        },
        py::arg("entry"), py::arg("expected_key") = py::none(),
        py::arg("expected_inputs") = py::none());
    // M4 Task 1 — shared codegen primitives (byte-neutral ports). The
    // float-literal helpers take the pre-rendered Python repr so int and
    // float values keep their distinct spellings.
    // -----------------------------------------------------------------
    module.def(
        "_codegen_precision_spec",
        [](const std::string& precision) {
            return json_to_dict(
                symmetrix::codegen::precision_spec(precision));
        },
        py::arg("precision"));
    module.def(
        "_codegen_cpp_float",
        [](const py::object& value) {
            return symmetrix::codegen::cpp_float(
                py_repr_text(value));
        },
        py::arg("value"));
    module.def(
        "_codegen_cpp_scalar",
        [](const py::object& value, const std::string& scalar_type) {
            return symmetrix::codegen::cpp_scalar(
                py_repr_text(value), scalar_type);
        },
        py::arg("value"), py::arg("scalar_type"));
    module.def(
        "_codegen_mh1_cpp_float",
        [](const py::object& value) {
            return symmetrix::codegen::mh1_cpp_float(py_repr_text(value));
        },
        py::arg("value"));
    module.def(
        "_codegen_scalar_pointer",
        [](const std::string& field, const std::string& scalar_type,
           bool opaque) {
            return symmetrix::codegen::scalar_pointer(
                field, scalar_type, opaque);
        },
        py::arg("field"), py::arg("scalar_type"), py::arg("opaque"));
    module.def(
        "_codegen_mutable_scalar_pointer",
        [](const std::string& field, const std::string& scalar_type,
           bool opaque) {
            return symmetrix::codegen::mutable_scalar_pointer(
                field, scalar_type, opaque);
        },
        py::arg("field"), py::arg("scalar_type"), py::arg("opaque"));
    module.def(
        "_codegen_staged_reverse_shared_memory_bytes",
        [](long long tile, long long edge_harmonics,
           long long source_harmonics, long long channels,
           long long scalar_size) {
            return symmetrix::codegen::staged_reverse_shared_memory_bytes(
                tile, edge_harmonics, source_harmonics, channels,
                scalar_size);
        },
        py::arg("tile"), py::arg("edge_harmonics"),
        py::arg("source_harmonics"), py::arg("channels"),
        py::arg("scalar_size"));
    module.def(
        "_codegen_gpu_scalar_size",
        [](const std::string& precision) {
            return symmetrix::codegen::gpu_scalar_size(precision);
        },
        py::arg("precision"));
    module.def(
        "_codegen_gpu_launch_plan",
        [](const std::string& backend, const std::string& artifact_kind) {
            return json_to_dict(
                symmetrix::codegen::gpu_launch_plan(backend, artifact_kind));
        },
        py::arg("backend"), py::arg("artifact_kind"));
    module.def(
        "_codegen_gpu_target_json",
        [](const py::object& target) {
            return symmetrix::codegen::gpu_target_canonical_json(
                py_to_json(target));
        },
        py::arg("target"));
    module.def(
        "_codegen_kernel_schedule_json",
        [](const py::object& schedule) {
            return symmetrix::codegen::kernel_schedule_canonical_json(
                py_to_json(schedule));
        },
        py::arg("schedule"));
    module.def(
        "_codegen_launch_plan_json",
        [](const py::object& launch_plan) {
            return symmetrix::codegen::launch_plan_canonical_json(
                py_to_json(launch_plan));
        },
        py::arg("launch_plan"));
    module.def(
        "_codegen_gpu_identity",
        [](const py::object& program, const py::object& target,
           const py::object& schedule, const py::object& launch_plan) {
            return symmetrix::codegen::gpu_codegen_identity(
                py_to_json(program), py_to_json(target),
                py_to_json(schedule), py_to_json(launch_plan));
        },
        py::arg("program"), py::arg("target"), py::arg("schedule"),
        py::arg("launch_plan"));
    module.def(
        "_codegen_hip_target_metadata",
        [](const py::object& target) {
            return json_to_dict(
                symmetrix::codegen::hip_target_metadata(py_to_json(target)));
        },
        py::arg("target"));
    module.def(
        "_codegen_contract_groups",
        [](const py::object& contract) {
            return json_to_py(
                symmetrix::codegen::contract_groups(py_to_json(contract)));
        },
        py::arg("contract"));
    module.def(
        "_codegen_fixed_weight_path_rows",
        [](const py::object& contract) {
            return json_to_py(
                symmetrix::codegen::fixed_weight_path_rows(
                    py_to_json(contract)));
        },
        py::arg("contract"));
    module.def(
        "_codegen_m0_terms",
        [](const py::object& contract) {
            return json_to_py(
                symmetrix::codegen::m0_terms(py_to_json(contract)));
        },
        py::arg("contract"));
    module.def(
        "_codegen_rtc_include_text",
        [](const std::string& header_text) {
            return symmetrix::codegen::rtc_include_text(header_text);
        },
        py::arg("header_text"));
    module.def(
        "_codegen_convert_precision_v2_source",
        [](const std::string& source, const std::string& backend,
           const std::string& precision) {
            return symmetrix::codegen::convert_precision_v2_source(
                source, backend, precision);
        },
        py::arg("source"), py::arg("backend"), py::arg("precision"));
    module.def(
        "_codegen_convert_gpu_module_precision",
        [](const std::string& source, const std::string& precision) {
            return symmetrix::codegen::convert_gpu_module_precision(
                source, precision);
        },
        py::arg("source"), py::arg("precision"));
    module.def(
        "_codegen_convert_host_spline_precision",
        [](const std::string& source, const std::string& precision) {
            return symmetrix::codegen::convert_host_spline_precision(
                source, precision);
        },
        py::arg("source"), py::arg("precision"));
}
