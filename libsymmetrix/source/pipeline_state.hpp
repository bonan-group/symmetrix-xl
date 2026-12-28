#pragma once

// Native logical-state comparison for lockstep pipeline qualification.
//
// A `PipelineStateView` describes pipeline-visible logical state, never raw
// process memory: per-field dtype, declared shape, active logical extent,
// validity, alias contract, and an optional declared numerical policy per
// backend. Retained capacity, guards, and tails are carried as layout
// metadata; they are never compared as logical payload and never read as
// floating values.
//
// Policy resolution is caller per-field override, then the field's declared
// policy for the active backend, then the scalar fallback. Integral values
// and contractually exact metadata are always compared bit-exactly. On a
// device backend an `atomic` or `atomic_dependent` field without a declared
// nonzero `(atol, rtol)` policy is a schema error: the scalar fallback never
// rescues it into a bitwise comparison.
//
// `PipelineFieldSignature` is a compact per-field checksum of the active
// logical payload and retained layout tail. It exists only to diagnose net
// mutation of a field inside one pipeline across a transition; it is never a
// cross-pipeline numerical verdict.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace symmetrix::pipeline_state {

// Supported policy backends. Anything else is a schema error: the backend
// names the declaration namespace that supplies measured numerical policy.
enum class PipelineBackend {
    host,
    sm_120,
    gfx906,
    gfx908,
    gfx90a,
    gfx928,
    gfx936,
    gfx940,
    gfx942,
    gfx1030,
    gfx1100,
    gfx1103,
    gfx1151,
    gfx1201,
};

PipelineBackend parse_pipeline_backend(const std::string& name);
const char* pipeline_backend_name(PipelineBackend backend);

// Determinism classification of a logical field.
enum class PipelineDeterminism { deterministic, atomic, atomic_dependent };

PipelineDeterminism parse_pipeline_determinism(const std::string& name);
const char* pipeline_determinism_name(PipelineDeterminism value);

enum class PipelineFieldDType { int32, float32, float64 };

PipelineFieldDType parse_pipeline_dtype(const std::string& name);
const char* pipeline_dtype_name(PipelineFieldDType dtype);
std::size_t pipeline_dtype_size(PipelineFieldDType dtype);

enum class PipelineMemorySpace { host, device };

// A caller-supplied numerical policy for one comparison. Zero absolute and
// relative tolerance means raw-bit equality (including signed zero).
struct PipelineComparisonPolicy {
    double atol = 0.0;
    double rtol = 0.0;
    // Optional declared ULP contract, retained from the backend registry.
    std::optional<double> max_ulp;
    // Advisory ULP excess is a diagnostic, not a failure.
    bool ulp_advisory = true;
};

// The policy a verdict was actually computed with, plus where it came from
// ("override", "declared", "scalar", or "exact").
struct PipelineResolvedPolicy {
    double atol = 0.0;
    double rtol = 0.0;
    std::optional<double> max_ulp;
    bool ulp_advisory = true;
    bool bitwise = false;
    bool exact = false;
    std::string source;
};

struct PipelineFieldView {
    std::string name;
    PipelineFieldDType dtype = PipelineFieldDType::float32;
    PipelineMemorySpace space = PipelineMemorySpace::host;
    // Declared logical shape. The product must fit inside the retained
    // capacity; only `active_elements` are significant.
    std::vector<std::int64_t> shape;
    // Significant leading elements of the flat logical payload.
    std::int64_t active_elements = 0;
    // Retained allocation extent. Never compared as logical payload.
    std::int64_t capacity_elements = 0;
    // Byte stride between flat elements; `0` means the natural dtype size.
    std::int64_t item_stride_bytes = 0;
    // Guard elements before the logical region and after the retained
    // capacity. Guard regions are `item_stride_bytes` wide per element.
    std::int64_t leading_guard_elements = 0;
    std::int64_t trailing_guard_elements = 0;
    // Optional fixed canary byte for each guard region; when absent, guards
    // are only required to be unchanged by a transition.
    std::optional<std::uint8_t> leading_canary;
    std::optional<std::uint8_t> trailing_canary;
    // First active element, in `space`. Device views must live in the memory
    // space of Kokkos' default execution space. A null owner is only legal for
    // a true-empty view: no active elements, no retained capacity, and no
    // guard elements, since every accessible region requires storage.
    const void* data = nullptr;
    bool valid = true;
    // Partial-validity/sentinel rule identity ("" means fully valid).
    std::string partial_validity;
    // Alias contract: group name plus "exact"/"disjoint" ("" means none),
    // and the peer name whose logical storage this field shares.
    std::string alias_group;
    std::string alias_relation;
    std::string exact_alias_of;
    // The field contract must hold at least one nonzero active element in the
    // transition pre-state.
    bool nonzero_required = false;
    // The field contract requires finite values; NaN/Inf fail even when the
    // representations match.
    bool finite_required = false;
    // Integral values and metadata compare exactly, never by tolerance.
    bool exact = false;
    PipelineDeterminism determinism = PipelineDeterminism::deterministic;
    // Backend declarations use names such as "host", "sm_120", or "gfx1151".
    std::map<std::string, PipelineComparisonPolicy> declared_policies;
};

struct PipelineStateView {
    // "host", "sm_120", or a supported canonical "gfx<arch>" target.
    std::string backend;
    // Optional semantic checkpoint identity recorded in reports.
    std::string checkpoint;
    std::map<std::string, PipelineFieldView> fields;
};

struct PipelineStateSnapshot {
    PipelineStateView view;
    // Type-erased host/device allocations backing every accessible field
    // region. Exact aliases share one allocation and retain their identity.
    std::vector<std::shared_ptr<void>> storage;
};

struct PipelineTransition {
    // Stage or transition identity for diagnostics.
    std::string name;
    // Field -> access role: "read_only", "writable", "read_modify_write", or
    // "unused". Absent fields are "unused".
    std::map<std::string, std::string> access;
};

// Compact own-state checksum of active payload and retained layout tail.
struct PipelineFieldSignature {
    std::string name;
    std::int64_t elements = 0;
    std::uint64_t sum0 = 0;
    std::uint64_t sum1 = 0;
    std::int64_t tail_elements = 0;
    std::uint64_t tail_sum0 = 0;
    std::uint64_t tail_sum1 = 0;

    bool operator==(const PipelineFieldSignature& other) const noexcept
    {
        return elements == other.elements && sum0 == other.sum0
            && sum1 == other.sum1 && tail_elements == other.tail_elements
            && tail_sum0 == other.tail_sum0 && tail_sum1 == other.tail_sum1;
    }
    bool operator!=(const PipelineFieldSignature& other) const noexcept
    {
        return !(*this == other);
    }
};

struct PipelineFieldReport {
    std::string name;
    PipelineFieldDType dtype = PipelineFieldDType::float32;
    // Determinism declared by the reference field schema.
    PipelineDeterminism determinism = PipelineDeterminism::deterministic;
    bool compared = false;
    std::int64_t compared_elements = 0;
    PipelineResolvedPolicy policy;
    std::int64_t first_mismatch_index = -1;
    double first_reference = 0.0;
    double first_candidate = 0.0;
    std::int64_t mismatch_count = 0;
    double max_abs_error = 0.0;
    // Maximum finite absolute reference magnitude over the compared payload,
    // independent of error, tolerance, and determinism classification.
    double max_abs_reference = 0.0;
    double max_rel_error = 0.0;
    bool bitwise_drift = false;
    std::int64_t bitwise_drift_count = 0;
    std::int64_t first_bitwise_drift_index = -1;
    std::int64_t ulp_excess_count = 0;
    double max_ulp_distance = 0.0;
    std::int64_t first_nonfinite_index = -1;
    bool policy_failed = false;
};

struct PipelineComparisonReport {
    std::string backend;
    std::string checkpoint;
    bool ok = true;
    // `fields` narrowed the diagnostic coverage.
    bool coverage_reduced = false;
    // Sorted unique "<field>:<code>" structural mismatches. Codes are
    // "dtype", "shape", "extent", "validity", "validity_rule", "alias",
    // "space", "missing", and "extra".
    std::vector<std::string> structural_errors;
    // One entry per selected common field, in name order.
    std::vector<PipelineFieldReport> fields;
    // Sorted unique names of fields whose numerical policy failed.
    std::vector<std::string> failing_fields;
    // Logical payload bytes copied device->host. Always zero: comparisons
    // reduce on the native execution space and read back summaries only.
    std::int64_t device_to_host_payload_bytes = 0;
    // Scalar summary bytes copied device->host (reduction results).
    std::int64_t device_to_host_bytes = 0;
};

// Caller per-field override, then route/backend declaration, then scalar
// fallback. Throws std::invalid_argument for an unsupported backend or a
// malformed policy. On a device backend an atomic/atomic-dependent field must
// also declare a nonzero route policy regardless of any override: the
// declaration is a schema obligation; only numerical values follow precedence.
PipelineResolvedPolicy resolve_pipeline_field_policy(
    const PipelineFieldView& field,
    PipelineBackend backend,
    const PipelineComparisonPolicy& scalar_policy,
    const std::optional<PipelineComparisonPolicy>& override_policy = std::nullopt);

// Copy every field's guards, retained capacity, and active payload into
// snapshot-owned storage in its original memory space. The copy is immutable
// by convention and remains valid after the donor advances, resets, or dies.
PipelineStateSnapshot copy_pipeline_state(const PipelineStateView& state);

// Compact own-state signature of the active logical payload. Throws when the
// field is invalid or its view is malformed; invalid storage is never read.
PipelineFieldSignature pipeline_field_signature(const PipelineFieldView& field);

// Compares every valid common field, or only `fields` when non-empty. Both
// views must declare the same backend. A field pair that disagrees on the
// finite-value contract or on the resolved numerical policy is a contract
// change and throws std::invalid_argument.
PipelineComparisonReport compare_pipeline_state(
    const PipelineStateView& reference,
    const PipelineStateView& development,
    const PipelineComparisonPolicy& policy,
    const std::vector<std::string>& fields = {});

// Overload with caller per-field overrides layered above declared policies.
PipelineComparisonReport compare_pipeline_state(
    const PipelineStateView& reference,
    const PipelineStateView& development,
    const PipelineComparisonPolicy& policy,
    const std::map<std::string, PipelineComparisonPolicy>& field_overrides,
    const std::vector<std::string>& fields = {});

// Net read-only mutation, validity, alias, writable-logical-tail,
// guard/integrity, and nonzero-precondition violations as sorted unique
// "<field>:<code>" strings: "presence", "integrity", "validity", "alias",
// "guard", "logical_tail", "read_only_mutation", "nonzero".
std::vector<std::string> verify_pipeline_transition(
    const PipelineStateView& before,
    const PipelineStateView& after,
    const PipelineTransition& transition);

} // namespace symmetrix::pipeline_state
