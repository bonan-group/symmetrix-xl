// Private pybind adapters for the native logical-state comparison.
//
// Production numerical callers use the C++ API in `pipeline_state.hpp` with
// their own host or device views. These adapters exist only for qualification
// tests: they accept descriptor dictionaries with NumPy storage, keep every
// Python object alive for the duration of the native call, and never expose a
// dangling raw array owner. Nothing here downloads a logical payload.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Kokkos_Core.hpp>

#include "pipeline_state.hpp"
#include "tools_kokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using symmetrix::pipeline_state::PipelineComparisonPolicy;
using symmetrix::pipeline_state::PipelineComparisonReport;
using symmetrix::pipeline_state::PipelineFieldDType;
using symmetrix::pipeline_state::PipelineFieldView;
using symmetrix::pipeline_state::PipelineMemorySpace;
using symmetrix::pipeline_state::PipelineStateView;
using symmetrix::pipeline_state::PipelineTransition;

bool has_key(const py::dict& dict, const char* key)
{
    return dict.contains(py::str(key));
}

py::object value_of(const py::dict& dict, const char* key)
{
    return dict[py::str(key)];
}

std::string string_value(const py::dict& dict, const char* key,
    const std::string& fallback)
{
    if (!has_key(dict, key))
        return fallback;
    const py::object value = value_of(dict, key);
    if (value.is_none())
        return fallback;
    if (!py::isinstance<py::str>(value))
        throw py::type_error(std::string("Pipeline state entry '")+key
            +"' must be a string.");
    return value.cast<std::string>();
}

bool bool_value(const py::dict& dict, const char* key, const bool fallback)
{
    if (!has_key(dict, key))
        return fallback;
    const py::object value = value_of(dict, key);
    if (value.is_none())
        return fallback;
    return value.cast<bool>();
}

std::int64_t int_value(const py::dict& dict, const char* key,
    const std::int64_t fallback)
{
    if (!has_key(dict, key))
        return fallback;
    const py::object value = value_of(dict, key);
    if (value.is_none())
        return fallback;
    return value.cast<std::int64_t>();
}

std::optional<std::uint8_t> canary_value(const py::dict& dict, const char* key)
{
    if (!has_key(dict, key))
        return std::nullopt;
    const py::object value = value_of(dict, key);
    if (value.is_none())
        return std::nullopt;
    const std::int64_t canary = value.cast<std::int64_t>();
    if (canary < 0 || canary > 255)
        throw py::value_error(std::string("Pipeline guard canary '")+key
            +"' must fit in one byte.");
    return static_cast<std::uint8_t>(canary);
}

std::vector<std::int64_t> shape_value(const py::dict& dict)
{
    std::vector<std::int64_t> shape;
    if (!has_key(dict, "shape"))
        return shape;
    const py::object value = value_of(dict, "shape");
    if (value.is_none())
        return shape;
    if (!py::isinstance<py::sequence>(value))
        throw py::type_error("Pipeline field shape must be a sequence of integers.");
    for (const auto& entry : py::reinterpret_borrow<py::sequence>(value))
        shape.push_back(entry.cast<std::int64_t>());
    return shape;
}

PipelineComparisonPolicy policy_value(const py::dict& dict)
{
    PipelineComparisonPolicy policy;
    if (has_key(dict, "atol"))
        policy.atol = value_of(dict, "atol").cast<double>();
    if (has_key(dict, "rtol"))
        policy.rtol = value_of(dict, "rtol").cast<double>();
    if (has_key(dict, "max_ulp")) {
        const py::object value = value_of(dict, "max_ulp");
        if (!value.is_none())
            policy.max_ulp = value.cast<double>();
    }
    if (has_key(dict, "ulp_advisory"))
        policy.ulp_advisory = value_of(dict, "ulp_advisory").cast<bool>();
    return policy;
}

std::map<std::string, PipelineComparisonPolicy> declared_policies_value(
    const py::dict& dict)
{
    std::map<std::string, PipelineComparisonPolicy> policies;
    if (!has_key(dict, "declared_policies"))
        return policies;
    const py::object value = value_of(dict, "declared_policies");
    if (value.is_none())
        return policies;
    for (const auto& entry : value.cast<py::dict>())
        policies.emplace(entry.first.cast<std::string>(),
            policy_value(entry.second.cast<py::dict>()));
    return policies;
}

py::dtype dtype_object(const PipelineFieldDType dtype)
{
    switch (dtype) {
    case PipelineFieldDType::int32:
        return py::dtype::of<std::int32_t>();
    case PipelineFieldDType::float32:
        return py::dtype::of<float>();
    case PipelineFieldDType::float64:
        return py::dtype::of<double>();
    }
    throw std::invalid_argument("Pipeline field dtype is unknown.");
}

py::array storage_value(const py::dict& dict, const std::string& name,
    const PipelineFieldDType dtype, const std::int64_t expected_elements)
{
    if (!has_key(dict, "storage"))
        throw py::value_error("Pipeline field '"+name+"' requires a storage array.");
    const py::object value = value_of(dict, "storage");
    if (!py::isinstance<py::array>(value))
        throw py::type_error("Pipeline field '"+name
            +"' storage must be a NumPy array.");
    const py::array array = py::reinterpret_borrow<py::array>(value);
    const py::buffer_info info = array.request();
    if (info.ndim != 1)
        throw std::invalid_argument("Pipeline field '"+name
            +"' storage must be one-dimensional.");
    const py::dtype actual(py::reinterpret_borrow<py::object>(array.dtype()));
    if (!actual.equal(dtype_object(dtype)))
        throw std::invalid_argument("Pipeline field '"+name
            +"' storage has an invalid dtype or endianness.");
    if (info.strides.size() != 1
        || info.strides[0] != static_cast<py::ssize_t>(info.itemsize))
        throw std::invalid_argument("Pipeline field '"+name
            +"' storage must be C-contiguous.");
    if (info.shape.size() != 1 || info.shape[0] != expected_elements)
        throw std::invalid_argument("Pipeline field '"+name
            +"' storage length does not match its layout extents.");
    return array;
}

struct ConvertedField {
    PipelineFieldView view;
    py::array storage;
    const char* storage_base = nullptr;
    std::optional<Kokkos::View<char*>> device_buffer;
};

ConvertedField convert_field(const std::string& name, const py::handle& object)
{
    if (!py::isinstance<py::dict>(object))
        throw py::type_error("Pipeline field '"+name
            +"' descriptor must be a mapping.");
    const py::dict descriptor = py::reinterpret_borrow<py::dict>(object);
    ConvertedField converted;
    auto& view = converted.view;
    view.name = name;
    view.dtype = symmetrix::pipeline_state::parse_pipeline_dtype(
        string_value(descriptor, "dtype", "float32"));
    const std::string space = string_value(descriptor, "space", "host");
    if (space == "host") {
        view.space = PipelineMemorySpace::host;
    } else if (space == "device") {
        view.space = PipelineMemorySpace::device;
    } else {
        throw py::value_error("Pipeline field '"+name
            +"' declares an unsupported memory space '"+space+"'.");
    }
    view.shape = shape_value(descriptor);
    std::optional<std::int64_t> active;
    std::optional<std::int64_t> capacity;
    if (has_key(descriptor, "active_elements"))
        active = int_value(descriptor, "active_elements", 0);
    if (has_key(descriptor, "capacity_elements"))
        capacity = int_value(descriptor, "capacity_elements", 0);
    if (view.shape.empty()) {
        const std::int64_t fallback = active ? *active : capacity.value_or(0);
        view.shape.push_back(fallback);
    }
    std::int64_t shape_elements = 1;
    for (const auto dimension : view.shape) {
        if (dimension < 0)
            throw py::value_error("Pipeline field '"+name
                +"' declares a negative shape entry.");
        if (dimension != 0
            && shape_elements
                > std::numeric_limits<std::int64_t>::max()/dimension)
            throw py::value_error("Pipeline field '"+name
                +"' declares an overflowing shape.");
        shape_elements *= dimension;
    }
    view.active_elements = active.value_or(shape_elements);
    view.capacity_elements = capacity.value_or(
        std::max(view.active_elements, shape_elements));
    view.item_stride_bytes = int_value(descriptor, "item_stride_bytes", 0);
    view.leading_guard_elements = int_value(
        descriptor, "leading_guard_elements", 0);
    view.trailing_guard_elements = int_value(
        descriptor, "trailing_guard_elements", 0);
    view.leading_canary = canary_value(descriptor, "leading_canary");
    view.trailing_canary = canary_value(descriptor, "trailing_canary");
    view.valid = bool_value(descriptor, "valid", true);
    view.partial_validity = string_value(descriptor, "partial_validity", "");
    view.alias_group = string_value(descriptor, "alias_group", "");
    view.alias_relation = string_value(descriptor, "alias_relation", "");
    view.exact_alias_of = string_value(descriptor, "exact_alias_of", "");
    view.nonzero_required = bool_value(descriptor, "nonzero_required", false);
    view.finite_required = bool_value(descriptor, "finite_required", false);
    view.exact = bool_value(descriptor, "exact", false);
    view.determinism = symmetrix::pipeline_state::parse_pipeline_determinism(
        string_value(descriptor, "determinism", "deterministic"));
    view.declared_policies = declared_policies_value(descriptor);
    const std::size_t itemsize
        = symmetrix::pipeline_state::pipeline_dtype_size(view.dtype);
    if (view.item_stride_bytes != 0
        && static_cast<std::size_t>(view.item_stride_bytes) != itemsize)
        throw py::value_error("Pipeline field '"+name
            +"' test storage must be contiguous.");
    const std::int64_t maximum_extent
        = std::numeric_limits<std::int64_t>::max();
    if (view.leading_guard_elements < 0 || view.capacity_elements < 0
        || view.trailing_guard_elements < 0)
        throw py::value_error("Pipeline field '"+name
            +"' declares negative layout extents.");
    if (view.leading_guard_elements > maximum_extent - view.capacity_elements
        || view.leading_guard_elements+view.capacity_elements
            > maximum_extent - view.trailing_guard_elements)
        throw py::value_error("Pipeline field '"+name
            +"' layout extents overflow.");
    const std::int64_t expected = view.leading_guard_elements
        +view.capacity_elements+view.trailing_guard_elements;
    // A `None` storage descriptor models a true-empty field: the native view
    // validation decides whether the declared extents are accessible without
    // an owner.
    const bool has_storage = has_key(descriptor, "storage")
        && !value_of(descriptor, "storage").is_none();
    if (!has_storage) {
        converted.storage_base = nullptr;
        view.data = nullptr;
        return converted;
    }
    if (static_cast<std::uint64_t>(expected)
        > static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max()/itemsize))
        throw py::value_error("Pipeline field '"+name
            +"' storage extents overflow.");
    converted.storage = storage_value(descriptor, name, view.dtype, expected);
    const py::buffer_info info = converted.storage.request();
    converted.storage_base = static_cast<const char*>(info.ptr);
    const std::int64_t leading_bytes = view.leading_guard_elements
        *static_cast<std::int64_t>(itemsize);
    if (view.space == PipelineMemorySpace::host) {
        view.data = converted.storage_base+leading_bytes;
        return converted;
    }
    const std::size_t bytes = static_cast<std::size_t>(expected)*itemsize;
    converted.device_buffer.emplace(
        "symmetrix_pipeline_state_test_storage", bytes);
    const Kokkos::View<const char*, Kokkos::HostSpace,
        Kokkos::MemoryUnmanaged> source(converted.storage_base, bytes);
    Kokkos::deep_copy(*converted.device_buffer, source);
    view.data = converted.device_buffer->data()+leading_bytes;
    return converted;
}

// Declared exact aliases share their peer's storage, exactly as the production
// view contract requires. The adapter refuses an aliased layout mismatch
// instead of silently fabricating a second owner for the same logical payload.
void apply_exact_aliases(std::vector<ConvertedField>& fields)
{
    std::map<std::string, std::size_t> positions;
    for (std::size_t index=0; index<fields.size(); ++index)
        positions.emplace(fields[index].view.name, index);
    for (auto& converted : fields) {
        if (converted.view.exact_alias_of.empty())
            continue;
        const auto position = positions.find(converted.view.exact_alias_of);
        if (position == positions.end())
            throw py::value_error("Pipeline field '"+converted.view.name
                +"' shares storage with the absent field '"
                +converted.view.exact_alias_of+"'.");
        const auto& peer = fields[position->second];
        if (peer.view.dtype != converted.view.dtype
            || peer.view.capacity_elements != converted.view.capacity_elements
            || peer.view.leading_guard_elements
                != converted.view.leading_guard_elements
            || peer.view.trailing_guard_elements
                != converted.view.trailing_guard_elements)
            throw py::value_error("Pipeline field '"+converted.view.name
                +"' shares storage without a matching layout.");
        converted.view.data = peer.view.data;
    }
}

struct ParsedState {
    PipelineStateView view;
    std::vector<ConvertedField> fields;
};

ParsedState parse_state(const py::dict& state)
{
    ParsedState parsed;
    parsed.view.backend = string_value(state, "backend", "host");
    parsed.view.checkpoint = string_value(state, "checkpoint", "");
    if (!has_key(state, "fields"))
        throw py::value_error("Pipeline state requires a fields mapping.");
    const py::dict fields = value_of(state, "fields").cast<py::dict>();
    for (const auto& entry : fields)
        parsed.fields.push_back(
            convert_field(entry.first.cast<std::string>(), entry.second));
    apply_exact_aliases(parsed.fields);
    for (const auto& field : parsed.fields)
        parsed.view.fields.emplace(field.view.name, field.view);
    return parsed;
}

void ensure_kokkos()
{
    if (!Kokkos::is_initialized())
        _init_kokkos();
}

py::object optional_double(const std::optional<double> value)
{
    return value ? py::cast(*value) : py::none();
}

py::dict report_to_dict(const PipelineComparisonReport& report)
{
    py::dict result;
    result[py::str("backend")] = report.backend;
    result[py::str("checkpoint")] = report.checkpoint;
    result[py::str("ok")] = report.ok;
    result[py::str("coverage_reduced")] = report.coverage_reduced;
    result[py::str("structural_errors")] = report.structural_errors;
    result[py::str("failing_fields")] = report.failing_fields;
    result[py::str("device_to_host_payload_bytes")]
        = report.device_to_host_payload_bytes;
    result[py::str("device_to_host_bytes")] = report.device_to_host_bytes;
    py::dict fields;
    for (const auto& field : report.fields) {
        py::dict entry;
        entry[py::str("name")] = field.name;
        entry[py::str("dtype")]
            = symmetrix::pipeline_state::pipeline_dtype_name(field.dtype);
        entry[py::str("determinism")]
            = symmetrix::pipeline_state::pipeline_determinism_name(
                field.determinism);
        entry[py::str("compared")] = field.compared;
        entry[py::str("compared_elements")] = field.compared_elements;
        entry[py::str("atol")] = field.policy.atol;
        entry[py::str("rtol")] = field.policy.rtol;
        entry[py::str("bitwise")] = field.policy.bitwise;
        entry[py::str("exact")] = field.policy.exact;
        entry[py::str("policy_source")] = field.policy.source;
        entry[py::str("max_ulp")] = optional_double(field.policy.max_ulp);
        entry[py::str("ulp_advisory")] = field.policy.ulp_advisory;
        entry[py::str("ulp_excess_count")] = field.ulp_excess_count;
        entry[py::str("max_ulp_distance")] = field.max_ulp_distance;
        entry[py::str("first_mismatch_index")] = field.first_mismatch_index;
        entry[py::str("first_reference")] = field.first_reference;
        entry[py::str("first_candidate")] = field.first_candidate;
        entry[py::str("mismatch_count")] = field.mismatch_count;
        entry[py::str("max_abs_error")] = field.max_abs_error;
        entry[py::str("max_abs_reference")] = field.max_abs_reference;
        entry[py::str("max_rel_error")] = field.max_rel_error;
        entry[py::str("bitwise_drift")] = field.bitwise_drift;
        entry[py::str("bitwise_drift_count")] = field.bitwise_drift_count;
        entry[py::str("first_bitwise_drift_index")]
            = field.first_bitwise_drift_index;
        entry[py::str("first_nonfinite_index")] = field.first_nonfinite_index;
        entry[py::str("policy_failed")] = field.policy_failed;
        fields[py::str(field.name)] = entry;
    }
    result[py::str("fields")] = fields;
    return result;
}

py::dict compare_for_testing(const py::dict& reference,
    const py::dict& development, const py::dict& policy,
    const py::object& fields)
{
    ensure_kokkos();
    const ParsedState reference_state = parse_state(reference);
    const ParsedState development_state = parse_state(development);
    const PipelineComparisonPolicy scalar_policy = policy_value(policy);
    std::map<std::string, PipelineComparisonPolicy> overrides;
    if (has_key(policy, "overrides"))
        for (const auto& entry
             : value_of(policy, "overrides").cast<py::dict>())
            overrides.emplace(entry.first.cast<std::string>(),
                policy_value(entry.second.cast<py::dict>()));
    std::vector<std::string> selected;
    if (!fields.is_none()) {
        if (!py::isinstance<py::sequence>(fields))
            throw py::type_error(
                "Pipeline comparison fields must be a sequence of names.");
        for (const auto& entry : py::reinterpret_borrow<py::sequence>(fields))
            selected.push_back(entry.cast<std::string>());
    }
    return report_to_dict(
        symmetrix::pipeline_state::compare_pipeline_state(reference_state.view,
            development_state.view, scalar_policy, overrides, selected));
}

py::list verify_for_testing(const py::dict& before, const py::dict& after,
    const py::dict& transition)
{
    ensure_kokkos();
    const ParsedState before_state = parse_state(before);
    const ParsedState after_state = parse_state(after);
    PipelineTransition parsed_transition;
    parsed_transition.name = string_value(transition, "name", "transition");
    if (has_key(transition, "access"))
        for (const auto& entry : value_of(transition, "access").cast<py::dict>())
            parsed_transition.access.emplace(entry.first.cast<std::string>(),
                entry.second.cast<std::string>());
    py::list violations;
    for (const auto& violation
         : symmetrix::pipeline_state::verify_pipeline_transition(
             before_state.view, after_state.view, parsed_transition))
        violations.append(py::str(violation));
    return violations;
}

} // namespace

void bind_pipeline_state(py::module_& m)
{
    m.def("_compare_pipeline_state_for_testing", &compare_for_testing,
        py::arg("reference"), py::arg("development"), py::arg("policy"),
        py::arg("fields") = py::none(),
        "Compare two logical pipeline states with native reductions.");
    m.def("_verify_pipeline_transition_for_testing", &verify_for_testing,
        py::arg("before"), py::arg("after"), py::arg("transition"),
        "Verify transition integrity against compact per-field signatures.");
}
