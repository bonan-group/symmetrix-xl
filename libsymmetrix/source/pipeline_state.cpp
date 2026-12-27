#include "pipeline_state.hpp"

#include "jit_stage_source_identity.hpp"
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace symmetrix::pipeline_state {
namespace {

using execution_space = Kokkos::DefaultExecutionSpace;
using policy_index_type = Kokkos::IndexType<std::int64_t>;

// Order-independent accumulator for one field. Every member is a min, max, or
// wrapping count, so the reduction result is deterministic regardless of
// arrival order.
struct Accumulator {
    std::int64_t compared = 0;
    std::int64_t first_fail = -1;
    double fail_reference = 0.0;
    double fail_candidate = 0.0;
    std::int64_t mismatch_count = 0;
    double max_abs = 0.0;
    double max_abs_reference = 0.0;
    double max_rel = 0.0;
    std::int64_t first_drift = -1;
    std::int64_t drift_count = 0;
    std::int64_t ulp_excess = 0;
    double max_ulp = 0.0;
    std::int64_t first_nonfinite = -1;

    KOKKOS_INLINE_FUNCTION
    void join(const Accumulator& other) noexcept
    {
        compared += other.compared;
        mismatch_count += other.mismatch_count;
        drift_count += other.drift_count;
        ulp_excess += other.ulp_excess;
        if (other.max_abs > max_abs)
            max_abs = other.max_abs;
        if (other.max_abs_reference > max_abs_reference)
            max_abs_reference = other.max_abs_reference;
        if (other.max_rel > max_rel)
            max_rel = other.max_rel;
        if (other.max_ulp > max_ulp)
            max_ulp = other.max_ulp;
        if (other.first_fail >= 0
            && (first_fail < 0 || other.first_fail < first_fail)) {
            first_fail = other.first_fail;
            fail_reference = other.fail_reference;
            fail_candidate = other.fail_candidate;
        }
        if (other.first_drift >= 0
            && (first_drift < 0 || other.first_drift < first_drift))
            first_drift = other.first_drift;
        if (other.first_nonfinite >= 0
            && (first_nonfinite < 0 || other.first_nonfinite < first_nonfinite))
            first_nonfinite = other.first_nonfinite;
    }
};

struct SignatureAccumulator {
    std::uint64_t sum0 = 0;
    std::uint64_t sum1 = 0;
    std::int64_t count = 0;

    KOKKOS_INLINE_FUNCTION
    void join(const SignatureAccumulator& other) noexcept
    {
        sum0 += other.sum0;
        sum1 += other.sum1;
        count += other.count;
    }
};

// The subset of a resolved policy that the device kernels need.
struct DevicePolicy {
    double atol = 0.0;
    double rtol = 0.0;
    bool bitwise = false;
    bool exact = false;
    bool finite_required = false;
    bool has_ulp = false;
    double max_ulp = 0.0;
    bool ulp_advisory = true;
};

KOKKOS_INLINE_FUNCTION
std::uint64_t mix_bits(std::uint64_t value) noexcept
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

template <class element_type>
KOKKOS_INLINE_FUNCTION
std::uint64_t element_bits(const element_type value) noexcept
{
    if constexpr (std::is_same_v<element_type, float>)
        return static_cast<std::uint64_t>(Kokkos::bit_cast<std::uint32_t>(value));
    else if constexpr (std::is_same_v<element_type, double>)
        return Kokkos::bit_cast<std::uint64_t>(value);
    else
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(value));
}

// Finiteness from the IEEE-754 exponent: the block is compiled with strict FP,
// but the bit test keeps host and device identical and allocation-free.
template <class element_type>
KOKKOS_INLINE_FUNCTION
bool element_is_finite(const element_type value) noexcept
{
    if constexpr (std::is_same_v<element_type, float>) {
        constexpr std::uint32_t exponent_mask = 0x7f800000u;
        return (Kokkos::bit_cast<std::uint32_t>(value) & exponent_mask)
            != exponent_mask;
    } else if constexpr (std::is_same_v<element_type, double>) {
        constexpr std::uint64_t exponent_mask = UINT64_C(0x7ff0000000000000);
        return (Kokkos::bit_cast<std::uint64_t>(value) & exponent_mask)
            != exponent_mask;
    } else {
        return true;
    }
}

template <class element_type>
KOKKOS_INLINE_FUNCTION
double element_value(const element_type value) noexcept
{
    return static_cast<double>(value);
}

// Monotone unsigned mapping of IEEE-754 raw bits: positives map to the upper
// half (`bits | 0x8000...`) and negatives to the complement, so ordering and
// unsigned distances stay total across the whole finite range. Signed
// representations could overflow int64 near +-INT64_MAX when positive and
// negative values are subtracted from each other.
KOKKOS_INLINE_FUNCTION
std::uint64_t ordered_float_bits(std::uint64_t bits, bool wide) noexcept
{
    if (!wide) {
        const std::uint32_t narrow = static_cast<std::uint32_t>(bits);
        return (narrow & 0x80000000u) != 0
            ? static_cast<std::uint64_t>(~narrow)
            : static_cast<std::uint64_t>(narrow) | 0x80000000ULL;
    }
    return (bits & 0x8000000000000000ULL) != 0
        ? ~bits
        : (bits | 0x8000000000000000ULL);
}

// ULP distance between two finite floats, measured on the monotone unsigned
// bit mapping. Callers only invoke this for finite values, where the mapping is
// total.
template <class element_type>
KOKKOS_INLINE_FUNCTION
double element_ulp_distance(const element_type reference,
    const element_type candidate) noexcept
{
    const bool wide = sizeof(element_type) == 8;
    const std::uint64_t reference_ordered = ordered_float_bits(
        element_bits<element_type>(reference), wide);
    const std::uint64_t candidate_ordered = ordered_float_bits(
        element_bits<element_type>(candidate), wide);
    const std::uint64_t difference = candidate_ordered >= reference_ordered
        ? candidate_ordered - reference_ordered
        : reference_ordered - candidate_ordered;
    return static_cast<double>(difference);
}

template <class element_type>
KOKKOS_INLINE_FUNCTION
void accumulate_element(const element_type reference,
    const element_type candidate, const std::int64_t index,
    const DevicePolicy& policy, Accumulator& accumulator) noexcept
{
    // Relative-error scale floor shared with the Foundation measured-policy
    // reduction: below it the relative criterion carries no information.
    constexpr double scale_floor = 1.0e-30;
    ++accumulator.compared;
    // Reference magnitude is an observation of the reference payload alone:
    // it is reduced before any error, tolerance, exactness, or determinism
    // branch so bitwise/exact fields report it too. Nonfinite values stay
    // governed by the existing nonfinite contract and never poison the max.
    if (element_is_finite<element_type>(reference)) {
        const double reference_value = element_value<element_type>(reference);
        const double reference_magnitude = reference_value < 0.0
            ? -reference_value : reference_value;
        if (reference_magnitude > accumulator.max_abs_reference)
            accumulator.max_abs_reference = reference_magnitude;
    }
    const bool drift = element_bits<element_type>(reference)
        != element_bits<element_type>(candidate);
    if (drift) {
        ++accumulator.drift_count;
        if (accumulator.first_drift < 0 || index < accumulator.first_drift)
            accumulator.first_drift = index;
    }
    const bool finite = element_is_finite<element_type>(reference)
        && element_is_finite<element_type>(candidate);
    if (!finite
        && (accumulator.first_nonfinite < 0
            || index < accumulator.first_nonfinite))
        accumulator.first_nonfinite = index;
    bool failed = false;
    if (policy.finite_required && !finite) {
        failed = true;
    } else if (policy.exact || policy.bitwise) {
        failed = drift;
    } else if (!finite) {
        // Tolerance arithmetic is undefined for NaN/Inf; only an identical
        // representation is accepted, and only when the contract permits it.
        failed = drift;
    } else {
        const double reference_value = element_value<element_type>(reference);
        const double candidate_value = element_value<element_type>(candidate);
        const double difference = candidate_value >= reference_value
            ? candidate_value - reference_value
            : reference_value - candidate_value;
        const double reference_magnitude = reference_value < 0.0
            ? -reference_value : reference_value;
        const double candidate_magnitude = candidate_value < 0.0
            ? -candidate_value : candidate_value;
        const double scale = reference_magnitude > candidate_magnitude
            ? reference_magnitude : candidate_magnitude;
        if (difference > accumulator.max_abs)
            accumulator.max_abs = difference;
        if (scale >= scale_floor) {
            const double relative = difference / scale;
            if (relative > accumulator.max_rel)
                accumulator.max_rel = relative;
        }
        const double bound = policy.atol + policy.rtol * reference_magnitude;
        failed = !(difference <= bound);
        if (policy.has_ulp) {
            const double distance = element_ulp_distance<element_type>(
                reference, candidate);
            if (distance > accumulator.max_ulp)
                accumulator.max_ulp = distance;
            if (distance > policy.max_ulp && scale >= scale_floor) {
                ++accumulator.ulp_excess;
                if (!policy.ulp_advisory)
                    failed = true;
            }
        }
    }
    if (failed) {
        ++accumulator.mismatch_count;
        if (accumulator.first_fail < 0 || index < accumulator.first_fail) {
            accumulator.first_fail = index;
            accumulator.fail_reference = element_value<element_type>(reference);
            accumulator.fail_candidate = element_value<element_type>(candidate);
        }
    }
}

struct DeviceScratch {
    std::optional<Kokkos::View<Accumulator, execution_space>> accumulator;
    std::optional<Kokkos::View<SignatureAccumulator, execution_space>> signature;
    std::optional<Kokkos::View<std::int64_t, execution_space>> counter;
    std::int64_t transferred_bytes = 0;
};

std::size_t field_stride_bytes(const PipelineFieldView& field);

std::int64_t field_element_stride(const PipelineFieldView& field)
{
    return static_cast<std::int64_t>(
        field_stride_bytes(field) / pipeline_dtype_size(field.dtype));
}

template <class element_type>
struct CompareReduction {
    using value_type = Accumulator;

    const element_type* reference;
    const element_type* candidate;
    std::int64_t reference_stride;
    std::int64_t candidate_stride;
    DevicePolicy policy;
    Accumulator* output;

    KOKKOS_INLINE_FUNCTION
    void init(value_type& accumulator) const
    {
        accumulator = Accumulator{};
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const
    {
        destination.join(source);
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::int64_t index, value_type& accumulator) const
    {
        accumulate_element<element_type>(reference[index*reference_stride],
            candidate[index*candidate_stride], index, policy, accumulator);
    }

    KOKKOS_INLINE_FUNCTION
    void final(value_type& accumulator) const
    {
        *output = accumulator;
    }
};

template <class element_type>
struct SignatureReduction {
    using value_type = SignatureAccumulator;

    const element_type* data;
    std::int64_t stride;
    SignatureAccumulator* output;

    KOKKOS_INLINE_FUNCTION
    void init(value_type& accumulator) const
    {
        accumulator = SignatureAccumulator{};
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const
    {
        destination.join(source);
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::int64_t index, value_type& accumulator) const
    {
        const std::uint64_t bits = element_bits<element_type>(data[index*stride]);
        const std::uint64_t mixed = mix_bits(
            bits ^ mix_bits(static_cast<std::uint64_t>(index)));
        accumulator.sum0 += mixed;
        accumulator.sum1 += mixed * mixed;
        ++accumulator.count;
    }

    KOKKOS_INLINE_FUNCTION
    void final(value_type& accumulator) const
    {
        *output = accumulator;
    }
};

template <class element_type>
struct NonzeroReduction {
    using value_type = std::int64_t;

    const element_type* data;
    std::int64_t stride;
    std::int64_t* output;

    KOKKOS_INLINE_FUNCTION
    void init(value_type& accumulator) const
    {
        accumulator = 0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const
    {
        destination += source;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::int64_t index, value_type& accumulator) const
    {
        if (data[index*stride] != element_type{})
            ++accumulator;
    }

    KOKKOS_INLINE_FUNCTION
    void final(value_type& accumulator) const
    {
        *output = accumulator;
    }
};

struct ByteRegionReduction {
    using value_type = std::int64_t;

    const char* first;
    const char* second;
    std::int64_t* output;

    KOKKOS_INLINE_FUNCTION
    void init(value_type& accumulator) const
    {
        accumulator = 0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const
    {
        destination += source;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::int64_t index, value_type& accumulator) const
    {
        if (first[index] != second[index])
            ++accumulator;
    }

    KOKKOS_INLINE_FUNCTION
    void final(value_type& accumulator) const
    {
        *output = accumulator;
    }
};

struct CanaryReduction {
    using value_type = std::int64_t;

    const char* data;
    std::int64_t bytes;
    char canary;
    std::int64_t* output;

    KOKKOS_INLINE_FUNCTION
    void init(value_type& accumulator) const
    {
        accumulator = 0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const
    {
        destination += source;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::int64_t index, value_type& accumulator) const
    {
        if (data[index] != canary)
            ++accumulator;
    }

    KOKKOS_INLINE_FUNCTION
    void final(value_type& accumulator) const
    {
        *output = accumulator;
    }
};

template <class element_type>
Accumulator compare_host(const PipelineFieldView& reference,
    const PipelineFieldView& candidate, const DevicePolicy& policy)
{
    Accumulator accumulator;
    const auto* reference_data = static_cast<const element_type*>(reference.data);
    const auto* candidate_data = static_cast<const element_type*>(candidate.data);
    const std::int64_t reference_stride = field_element_stride(reference);
    const std::int64_t candidate_stride = field_element_stride(candidate);
    for (std::int64_t index=0; index<reference.active_elements; ++index)
        accumulate_element<element_type>(
            reference_data[index*reference_stride],
            candidate_data[index*candidate_stride], index, policy, accumulator);
    return accumulator;
}

template <class element_type>
Accumulator reduce_compare_device(const PipelineFieldView& reference,
    const PipelineFieldView& candidate, const DevicePolicy& policy,
    DeviceScratch& scratch)
{
    if (!scratch.accumulator)
        scratch.accumulator.emplace("symmetrix_pipeline_state_accumulator");
    Kokkos::parallel_reduce(
        "symmetrix_pipeline_state_compare",
        Kokkos::RangePolicy<execution_space, policy_index_type>(
            0, reference.active_elements),
        CompareReduction<element_type>{
            static_cast<const element_type*>(reference.data),
            static_cast<const element_type*>(candidate.data),
            field_element_stride(reference),
            field_element_stride(candidate),
            policy,
            scratch.accumulator->data()});
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), *scratch.accumulator);
    scratch.transferred_bytes += static_cast<std::int64_t>(sizeof(Accumulator));
    return host();
}

template <class element_type>
SignatureAccumulator reduce_signature_device(const PipelineFieldView& field,
    const std::int64_t first, const std::int64_t count, DeviceScratch& scratch)
{
    if (!scratch.signature)
        scratch.signature.emplace("symmetrix_pipeline_state_signature");
    const std::int64_t stride = field_element_stride(field);
    const auto* data = static_cast<const element_type*>(field.data)+first*stride;
    Kokkos::parallel_reduce(
        "symmetrix_pipeline_state_signature",
        Kokkos::RangePolicy<execution_space, policy_index_type>(0, count),
        SignatureReduction<element_type>{
            data, stride, scratch.signature->data()});
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), *scratch.signature);
    scratch.transferred_bytes += static_cast<std::int64_t>(
        sizeof(SignatureAccumulator));
    return host();
}

template <class element_type>
SignatureAccumulator signature_host(const PipelineFieldView& field,
    const std::int64_t first, const std::int64_t count)
{
    SignatureAccumulator accumulator;
    const std::int64_t stride = field_element_stride(field);
    const auto* data = static_cast<const element_type*>(field.data)+first*stride;
    for (std::int64_t index=0; index<count; ++index) {
        const std::uint64_t bits = element_bits<element_type>(
            data[index*stride]);
        const std::uint64_t mixed = mix_bits(
            bits ^ mix_bits(static_cast<std::uint64_t>(index)));
        accumulator.sum0 += mixed;
        accumulator.sum1 += mixed * mixed;
        ++accumulator.count;
    }
    return accumulator;
}

template <class element_type>
bool nonzero_host(const PipelineFieldView& field)
{
    const auto* data = static_cast<const element_type*>(field.data);
    const std::int64_t stride = field_element_stride(field);
    for (std::int64_t index=0; index<field.active_elements; ++index)
        if (data[index*stride] != element_type{})
            return true;
    return false;
}

template <class element_type>
bool nonzero_device(const PipelineFieldView& field, DeviceScratch& scratch)
{
    if (!scratch.counter)
        scratch.counter.emplace("symmetrix_pipeline_state_counter");
    Kokkos::parallel_reduce(
        "symmetrix_pipeline_state_nonzero",
        Kokkos::RangePolicy<execution_space, policy_index_type>(
            0, field.active_elements),
        NonzeroReduction<element_type>{
            static_cast<const element_type*>(field.data),
            field_element_stride(field),
            scratch.counter->data()});
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), *scratch.counter);
    scratch.transferred_bytes += static_cast<std::int64_t>(sizeof(std::int64_t));
    return host() != 0;
}

std::size_t field_stride_bytes(const PipelineFieldView& field)
{
    const std::size_t natural = pipeline_dtype_size(field.dtype);
    if (field.item_stride_bytes <= 0)
        return natural;
    return static_cast<std::size_t>(field.item_stride_bytes);
}

void require_kokkos(const PipelineFieldView& field)
{
    if (field.space == PipelineMemorySpace::device
        && !Kokkos::is_initialized())
        throw std::logic_error(
            "Pipeline state device comparison requires an initialized Kokkos runtime.");
}

bool byte_regions_equal(const char* first, const char* second,
    const std::int64_t bytes, const bool device, DeviceScratch& scratch)
{
    if (bytes <= 0)
        return true;
    if (!device)
        return std::memcmp(first, second, static_cast<std::size_t>(bytes)) == 0;
    if (!scratch.counter)
        scratch.counter.emplace("symmetrix_pipeline_state_counter");
    Kokkos::parallel_reduce(
        "symmetrix_pipeline_state_region",
        Kokkos::RangePolicy<execution_space, policy_index_type>(0, bytes),
        ByteRegionReduction{first, second, scratch.counter->data()});
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), *scratch.counter);
    scratch.transferred_bytes += static_cast<std::int64_t>(sizeof(std::int64_t));
    return host() == 0;
}

bool region_is_canary(const PipelineFieldView& field, const std::int64_t offset,
    const std::int64_t bytes, const std::uint8_t canary, DeviceScratch& scratch)
{
    if (bytes <= 0)
        return true;
    if (field.data == nullptr)
        return false;
    const char* const base = static_cast<const char*>(field.data) + offset;
    if (field.space != PipelineMemorySpace::device) {
        for (std::int64_t index=0; index<bytes; ++index)
            if (base[index] != static_cast<char>(canary))
                return false;
        return true;
    }
    if (!scratch.counter)
        scratch.counter.emplace("symmetrix_pipeline_state_counter");
    Kokkos::parallel_reduce(
        "symmetrix_pipeline_state_canary",
        Kokkos::RangePolicy<execution_space, policy_index_type>(0, bytes),
        CanaryReduction{base, bytes, static_cast<char>(canary),
            scratch.counter->data()});
    const auto host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), *scratch.counter);
    scratch.transferred_bytes += static_cast<std::int64_t>(sizeof(std::int64_t));
    return host() == 0;
}

bool field_has_nonzero(const PipelineFieldView& field, DeviceScratch& scratch)
{
    if (field.active_elements <= 0)
        return false;
    const bool device = field.space == PipelineMemorySpace::device;
    switch (field.dtype) {
    case PipelineFieldDType::float32:
        return device ? nonzero_device<float>(field, scratch)
                      : nonzero_host<float>(field);
    case PipelineFieldDType::float64:
        return device ? nonzero_device<double>(field, scratch)
                      : nonzero_host<double>(field);
    case PipelineFieldDType::int32:
        return device ? nonzero_device<std::int32_t>(field, scratch)
                      : nonzero_host<std::int32_t>(field);
    }
    throw std::invalid_argument("Pipeline field dtype is unknown.");
}

PipelineFieldSignature field_signature(const PipelineFieldView& field,
    DeviceScratch& scratch)
{
    PipelineFieldSignature signature;
    signature.name = field.name;
    signature.elements = field.active_elements;
    signature.tail_elements = field.capacity_elements-field.active_elements;
    if (field.capacity_elements == 0)
        return signature;
    require_kokkos(field);
    const bool device = field.space == PipelineMemorySpace::device;
    const auto reduce_region = [&](const std::int64_t first,
                                   const std::int64_t count) {
        if (count == 0)
            return SignatureAccumulator{};
        switch (field.dtype) {
        case PipelineFieldDType::float32:
            return device
                ? reduce_signature_device<float>(field, first, count, scratch)
                : signature_host<float>(field, first, count);
        case PipelineFieldDType::float64:
            return device
                ? reduce_signature_device<double>(field, first, count, scratch)
                : signature_host<double>(field, first, count);
        case PipelineFieldDType::int32:
            return device
                ? reduce_signature_device<std::int32_t>(field, first, count, scratch)
                : signature_host<std::int32_t>(field, first, count);
        default:
            throw std::invalid_argument("Pipeline field dtype is unknown.");
        }
    };
    const auto active = reduce_region(0, field.active_elements);
    signature.sum0 = active.sum0;
    signature.sum1 = active.sum1;
    const auto tail = reduce_region(
        field.active_elements, signature.tail_elements);
    signature.tail_sum0 = tail.sum0;
    signature.tail_sum1 = tail.sum1;
    return signature;
}

Accumulator compare_field_payload(const PipelineFieldView& reference,
    const PipelineFieldView& candidate, const DevicePolicy& policy,
    DeviceScratch& scratch)
{
    // A true-empty payload has no accessible storage; never build a kernel
    // around a null owner.
    if (reference.active_elements <= 0)
        return Accumulator{};
    require_kokkos(reference);
    const bool device = reference.space == PipelineMemorySpace::device;
    switch (reference.dtype) {
    case PipelineFieldDType::float32:
        return device
            ? reduce_compare_device<float>(reference, candidate, policy, scratch)
            : compare_host<float>(reference, candidate, policy);
    case PipelineFieldDType::float64:
        return device
            ? reduce_compare_device<double>(reference, candidate, policy, scratch)
            : compare_host<double>(reference, candidate, policy);
    case PipelineFieldDType::int32:
        return device
            ? reduce_compare_device<std::int32_t>(reference, candidate, policy,
                  scratch)
            : compare_host<std::int32_t>(reference, candidate, policy);
    }
    throw std::invalid_argument("Pipeline field dtype is unknown.");
}

void validate_policy_values(const PipelineComparisonPolicy& policy,
    const std::string& field_name)
{
    const auto require_nonnegative = [&] (const double value, const char* label) {
        if (!(value >= 0.0) || value > std::numeric_limits<double>::max())
            throw std::invalid_argument("Pipeline field '"+field_name
                +"' declares an invalid "+label+".");
    };
    require_nonnegative(policy.atol, "absolute tolerance");
    require_nonnegative(policy.rtol, "relative tolerance");
    if (policy.max_ulp)
        require_nonnegative(*policy.max_ulp, "ULP bound");
}

PipelineResolvedPolicy resolve_policy(const PipelineFieldView& field,
    const PipelineComparisonPolicy& policy, const std::string& source)
{
    validate_policy_values(policy, field.name);
    PipelineResolvedPolicy resolved;
    resolved.atol = policy.atol;
    resolved.rtol = policy.rtol;
    resolved.max_ulp = policy.max_ulp;
    resolved.ulp_advisory = policy.ulp_advisory;
    resolved.bitwise = policy.atol == 0.0 && policy.rtol == 0.0;
    resolved.source = source;
    return resolved;
}

void validate_field_view(const PipelineFieldView& field)
{
    const std::string prefix = "Pipeline field '"+field.name+"' ";
    const std::size_t natural = pipeline_dtype_size(field.dtype);
    const std::int64_t stride = static_cast<std::int64_t>(field_stride_bytes(field));
    if (stride < static_cast<std::int64_t>(natural)
        || stride % static_cast<std::int64_t>(natural) != 0)
        throw std::invalid_argument(
            prefix+"has an item stride that is not a whole number of elements.");
    if (field.shape.empty())
        throw std::invalid_argument(prefix+"declares no logical shape.");
    std::int64_t shape_elements = 1;
    for (const std::int64_t dimension : field.shape) {
        if (dimension < 0)
            throw std::invalid_argument(prefix+"declares a negative shape entry.");
        if (dimension != 0
            && shape_elements
                > std::numeric_limits<std::int64_t>::max()/dimension)
            throw std::invalid_argument(prefix+"declares an overflowing shape.");
        shape_elements *= dimension;
    }
    if (field.active_elements < 0 || field.active_elements > shape_elements)
        throw std::invalid_argument(
            prefix+"declares an active extent outside its logical shape.");
    if (field.capacity_elements < shape_elements)
        throw std::invalid_argument(
            prefix+"declares a capacity smaller than its logical shape.");
    if (field.leading_guard_elements < 0 || field.trailing_guard_elements < 0)
        throw std::invalid_argument(prefix+"declares a negative guard extent.");
    // Byte extents are formed by multiplying each region by the item stride;
    // reject any extent that would overflow the int64 offset arithmetic.
    const std::int64_t maximum_extent
        = std::numeric_limits<std::int64_t>::max()/stride;
    if (field.active_elements > maximum_extent
        || field.capacity_elements > maximum_extent
        || field.leading_guard_elements > maximum_extent
        || field.trailing_guard_elements > maximum_extent)
        throw std::invalid_argument(
            prefix+"declares a byte extent that overflows its item stride.");
    // Every region this view can expose (active payload, retained capacity,
    // and either guard) requires storage. Transition integrity and guard
    // checks form offsets into those regions, so a null owner is only legal
    // for a true-empty view with no active, capacity, or guard extent.
    if (field.data == nullptr
        && (field.active_elements > 0 || field.capacity_elements > 0
            || field.leading_guard_elements > 0
            || field.trailing_guard_elements > 0))
        throw std::invalid_argument(
            prefix+"has no storage for its accessible bytes.");
    if (field.alias_relation != std::string()
        && field.alias_relation != "exact"
        && field.alias_relation != "disjoint")
        throw std::invalid_argument(
            prefix+"declares an unknown alias relation '"+field.alias_relation+"'.");
    if (field.alias_relation != std::string() && field.alias_group.empty())
        throw std::invalid_argument(
            prefix+"declares an alias relation without a group.");
    if (!field.exact_alias_of.empty()
        && (field.alias_group.empty() || field.alias_relation != "exact"))
        throw std::invalid_argument(
            prefix+"shares storage without an exact alias declaration.");
    for (const auto& [backend, policy] : field.declared_policies) {
        (void) parse_pipeline_backend(backend);
        validate_policy_values(policy, field.name);
    }
}

void validate_state(const PipelineStateView& state)
{
    (void) parse_pipeline_backend(state.backend);
    std::map<std::string, std::string> group_relations;
    for (const auto& [name, field] : state.fields) {
        if (field.name != name)
            throw std::invalid_argument("Pipeline state field key '"+name
                +"' does not match its view name '"+field.name+"'.");
        validate_field_view(field);
        if (!field.exact_alias_of.empty()) {
            const auto peer = state.fields.find(field.exact_alias_of);
            if (peer == state.fields.end())
                throw std::invalid_argument("Pipeline field '"+name
                    +"' shares storage with the absent field '"
                    +field.exact_alias_of+"'.");
            if (peer->second.alias_group != field.alias_group)
                throw std::invalid_argument("Pipeline field '"+name
                    +"' shares storage across alias groups.");
            if (!peer->second.exact_alias_of.empty())
                throw std::invalid_argument("Pipeline field '"+name
                    +"' declares a chained exact alias.");
        }
        if (field.alias_group.empty())
            continue;
        const auto inserted = group_relations.emplace(
            field.alias_group, field.alias_relation);
        if (!inserted.second && inserted.first->second != field.alias_relation)
            throw std::invalid_argument("Pipeline alias group '"+field.alias_group
                +"' mixes exact and disjoint relations.");
    }
}

std::map<std::string, std::set<std::string>> alias_groups(
    const PipelineStateView& state)
{
    std::map<std::string, std::set<std::string>> groups;
    for (const auto& [name, field] : state.fields)
        if (!field.alias_group.empty())
            groups[field.alias_group].insert(name);
    return groups;
}

const std::string* access_role(const PipelineTransition& transition,
    const std::string& name)
{
    const auto found = transition.access.find(name);
    return found == transition.access.end() ? nullptr : &found->second;
}

bool role_is_mutable(const std::string& role)
{
    return role == "writable" || role == "read_modify_write";
}

const char* const known_access_roles[] = {
    "read_only", "writable", "read_modify_write", "unused"};

void validate_transition(const PipelineTransition& transition)
{
    for (const auto& [name, role] : transition.access) {
        bool known = false;
        for (const char* const candidate : known_access_roles)
            known = known || role == candidate;
        if (!known)
            throw std::invalid_argument("Pipeline transition '"+transition.name
                +"' declares unknown access role '"+role+"' for field '"+name+"'.");
    }
}

bool alias_content_matches(const PipelineFieldView& first,
    const PipelineFieldView& second, DeviceScratch& scratch)
{
    if (!first.valid || !second.valid)
        return true;
    return field_signature(first, scratch) == field_signature(second, scratch);
}

void sort_unique(std::vector<std::string>& values)
{
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

} // namespace

const char* pipeline_backend_name(PipelineBackend backend)
{
    switch (backend) {
    case PipelineBackend::host: return "host";
    case PipelineBackend::sm_120: return "sm_120";
    case PipelineBackend::gfx906: return "gfx906";
    case PipelineBackend::gfx908: return "gfx908";
    case PipelineBackend::gfx90a: return "gfx90a";
    case PipelineBackend::gfx928: return "gfx928";
    case PipelineBackend::gfx936: return "gfx936";
    case PipelineBackend::gfx940: return "gfx940";
    case PipelineBackend::gfx942: return "gfx942";
    case PipelineBackend::gfx1030: return "gfx1030";
    case PipelineBackend::gfx1100: return "gfx1100";
    case PipelineBackend::gfx1103: return "gfx1103";
    case PipelineBackend::gfx1151: return "gfx1151";
    case PipelineBackend::gfx1201: return "gfx1201";
    }
    return "host";
}

PipelineBackend parse_pipeline_backend(const std::string& name)
{
    constexpr PipelineBackend backends[] = {
        PipelineBackend::host,
        PipelineBackend::sm_120,
        PipelineBackend::gfx906,
        PipelineBackend::gfx908,
        PipelineBackend::gfx90a,
        PipelineBackend::gfx928,
        PipelineBackend::gfx936,
        PipelineBackend::gfx940,
        PipelineBackend::gfx942,
        PipelineBackend::gfx1030,
        PipelineBackend::gfx1100,
        PipelineBackend::gfx1103,
        PipelineBackend::gfx1151,
        PipelineBackend::gfx1201,
    };
    for (const auto backend : backends)
        if (name == pipeline_backend_name(backend))
            return backend;
    // Any CUDA sm_<arch> target names the CUDA device comparison class, and
    // any HIP gfx<arch> target names the HIP device comparison class.
    if (stageidentity::is_cuda_target(name))
        return PipelineBackend::sm_120;
    if (stageidentity::is_gfx_target(name))
        return PipelineBackend::gfx1151;
    throw std::invalid_argument("Pipeline comparison backend '"+name
        +"' is unsupported; expected 'host', a CUDA 'sm_<arch>' target, or "
        "a HIP 'gfx<arch>' target.");
}

const char* pipeline_determinism_name(PipelineDeterminism value)
{
    switch (value) {
    case PipelineDeterminism::deterministic:
        return "deterministic";
    case PipelineDeterminism::atomic:
        return "atomic";
    case PipelineDeterminism::atomic_dependent:
        return "atomic_dependent";
    }
    return "deterministic";
}

PipelineDeterminism parse_pipeline_determinism(const std::string& name)
{
    if (name == "deterministic")
        return PipelineDeterminism::deterministic;
    if (name == "atomic")
        return PipelineDeterminism::atomic;
    if (name == "atomic_dependent")
        return PipelineDeterminism::atomic_dependent;
    throw std::invalid_argument("Pipeline determinism '"+name
        +"' is unknown; expected deterministic, atomic, or atomic_dependent.");
}

const char* pipeline_dtype_name(PipelineFieldDType dtype)
{
    switch (dtype) {
    case PipelineFieldDType::int32:
        return "int32";
    case PipelineFieldDType::float32:
        return "float32";
    case PipelineFieldDType::float64:
        return "float64";
    }
    return "float32";
}

PipelineFieldDType parse_pipeline_dtype(const std::string& name)
{
    if (name == "int32")
        return PipelineFieldDType::int32;
    if (name == "float32")
        return PipelineFieldDType::float32;
    if (name == "float64")
        return PipelineFieldDType::float64;
    throw std::invalid_argument("Pipeline field dtype '"+name
        +"' is unknown; expected int32, float32, or float64.");
}

std::size_t pipeline_dtype_size(PipelineFieldDType dtype)
{
    switch (dtype) {
    case PipelineFieldDType::int32:
    case PipelineFieldDType::float32:
        return sizeof(std::uint32_t);
    case PipelineFieldDType::float64:
        return sizeof(std::uint64_t);
    }
    return sizeof(std::uint32_t);
}

PipelineResolvedPolicy resolve_pipeline_field_policy(
    const PipelineFieldView& field, const PipelineBackend backend,
    const PipelineComparisonPolicy& scalar_policy,
    const std::optional<PipelineComparisonPolicy>& override_policy)
{
    validate_field_view(field);
    if (field.dtype == PipelineFieldDType::int32) {
        PipelineResolvedPolicy resolved;
        resolved.exact = true;
        resolved.bitwise = true;
        resolved.source = "exact";
        return resolved;
    }
    const char* const backend_name = pipeline_backend_name(backend);
    const bool requires_declaration = backend != PipelineBackend::host
        && field.determinism != PipelineDeterminism::deterministic;
    const auto declared = field.declared_policies.find(backend_name);
    // A route declaration is a schema obligation, not a fallback: a device
    // atomic/atomic-dependent field must declare a nonzero policy even when
    // the caller overrides the numerical values used for comparison.
    if (requires_declaration) {
        if (declared == field.declared_policies.end())
            throw std::invalid_argument("Pipeline field '"+field.name+"' is classified "
                +pipeline_determinism_name(field.determinism)
                +" on "+backend_name+" but declares no nonzero absolute/relative policy; "
                "the scalar fallback cannot satisfy an atomic field.");
        if (!(declared->second.atol > 0.0 || declared->second.rtol > 0.0))
            throw std::invalid_argument("Pipeline field '"+field.name+"' is classified "
                +pipeline_determinism_name(field.determinism)
                +" on "+backend_name+" but declares a zero absolute/relative policy.");
    }
    if (override_policy)
        return resolve_policy(field, *override_policy, "override");
    if (field.exact) {
        PipelineResolvedPolicy resolved;
        resolved.exact = true;
        resolved.bitwise = true;
        resolved.source = "exact";
        return resolved;
    }
    if (declared != field.declared_policies.end())
        return resolve_policy(field, declared->second, "declared");
    return resolve_policy(field, scalar_policy, "scalar");
}

PipelineStateSnapshot copy_pipeline_state(const PipelineStateView& state)
{
    validate_state(state);
    PipelineStateSnapshot snapshot;
    snapshot.view = state;
    snapshot.storage.reserve(state.fields.size());
    using CopyKey = std::tuple<std::uintptr_t, std::int64_t, std::int64_t,
        std::int64_t, std::int64_t, PipelineFieldDType, PipelineMemorySpace>;
    std::map<CopyKey, const void*> copies;

    for (auto& [name, field] : snapshot.view.fields) {
        const std::int64_t stride = static_cast<std::int64_t>(
            field_stride_bytes(field));
        if (field.leading_guard_elements
            > std::numeric_limits<std::int64_t>::max()
                -field.capacity_elements
            || field.leading_guard_elements+field.capacity_elements
            > std::numeric_limits<std::int64_t>::max()
                -field.trailing_guard_elements)
            throw std::invalid_argument("Pipeline field '"+name
                +"' has an overflowing retained allocation extent.");
        const std::int64_t elements = field.leading_guard_elements
            +field.capacity_elements+field.trailing_guard_elements;
        if (elements > std::numeric_limits<std::int64_t>::max()/stride)
            throw std::invalid_argument("Pipeline field '"+name
                +"' has an overflowing retained byte extent.");
        const std::int64_t bytes = elements*stride;
        if (bytes == 0)
            continue;
        const std::int64_t leading_bytes = field.leading_guard_elements*stride;
        const CopyKey key(reinterpret_cast<std::uintptr_t>(field.data), stride,
            field.leading_guard_elements, field.capacity_elements,
            field.trailing_guard_elements, field.dtype, field.space);
        if (const auto found = copies.find(key); found != copies.end()) {
            field.data = found->second;
            continue;
        }
        const auto* const source = static_cast<const std::byte*>(field.data)
            -leading_bytes;
        std::byte* destination = nullptr;
        if (field.space == PipelineMemorySpace::host) {
            auto copy = std::make_shared<std::vector<std::byte>>(
                static_cast<std::size_t>(bytes));
            std::memcpy(copy->data(), source, static_cast<std::size_t>(bytes));
            destination = copy->data();
            snapshot.storage.emplace_back(std::move(copy));
        } else {
            using memory_space = execution_space::memory_space;
            using owner_type = Kokkos::View<std::byte*, memory_space>;
            using source_type = Kokkos::View<const std::byte*, memory_space,
                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            auto copy = std::make_shared<owner_type>("pipeline snapshot",
                static_cast<std::size_t>(bytes));
            Kokkos::deep_copy(*copy, source_type(source,
                static_cast<std::size_t>(bytes)));
            destination = copy->data();
            snapshot.storage.emplace_back(std::move(copy));
        }
        field.data = destination+leading_bytes;
        copies.emplace(key, field.data);
    }
    return snapshot;
}

PipelineFieldSignature pipeline_field_signature(const PipelineFieldView& field)
{
    validate_field_view(field);
    if (!field.valid)
        throw std::invalid_argument("Pipeline field '"+field.name
            +"' has no valid payload to sign.");
    DeviceScratch scratch;
    return field_signature(field, scratch);
}

PipelineComparisonReport compare_pipeline_state(
    const PipelineStateView& reference, const PipelineStateView& development,
    const PipelineComparisonPolicy& policy,
    const std::vector<std::string>& fields)
{
    return compare_pipeline_state(reference, development, policy,
        std::map<std::string, PipelineComparisonPolicy>{}, fields);
}

PipelineComparisonReport compare_pipeline_state(
    const PipelineStateView& reference, const PipelineStateView& development,
    const PipelineComparisonPolicy& policy,
    const std::map<std::string, PipelineComparisonPolicy>& field_overrides,
    const std::vector<std::string>& fields)
{
    validate_state(reference);
    validate_state(development);
    if (reference.backend != development.backend)
        throw std::invalid_argument(
            "Pipeline comparison requires both states to declare the same backend.");
    const PipelineBackend backend = parse_pipeline_backend(reference.backend);
    const std::set<std::string> selected(fields.begin(), fields.end());
    for (const auto& name : selected)
        if (reference.fields.find(name) == reference.fields.end()
            && development.fields.find(name) == development.fields.end())
            throw std::invalid_argument(
                "Pipeline comparison selects unknown field '"+name+"'.");
    PipelineComparisonReport report;
    report.backend = reference.backend;
    report.checkpoint = reference.checkpoint;
    report.device_to_host_payload_bytes = 0;
    DeviceScratch scratch;
    // Coverage is measured against every valid common field, not only the
    // selected diagnostic subset.
    std::int64_t common_valid_fields = 0;
    for (const auto& [name, reference_field] : reference.fields) {
        const auto entry = development.fields.find(name);
        if (entry == development.fields.end())
            continue;
        const auto& candidate_field = entry->second;
        if (reference_field.dtype != candidate_field.dtype
            || reference_field.shape != candidate_field.shape
            || reference_field.active_elements != candidate_field.active_elements
            || reference_field.valid != candidate_field.valid
            || reference_field.partial_validity
                != candidate_field.partial_validity
            || reference_field.alias_group != candidate_field.alias_group
            || reference_field.alias_relation != candidate_field.alias_relation
            || reference_field.exact_alias_of
                != candidate_field.exact_alias_of
            || reference_field.space != candidate_field.space)
            continue;
        if (reference_field.valid)
            ++common_valid_fields;
    }
    const auto selected_field = [&] (const std::string& name) {
        return selected.empty() || selected.count(name) != 0;
    };
    const auto flag_structural = [&] (const std::string& name, const char* code) {
        report.structural_errors.push_back(name+":"+code);
    };
    for (const auto& [name, reference_field] : reference.fields) {
        if (!selected_field(name))
            continue;
        const auto candidate_entry = development.fields.find(name);
        if (candidate_entry == development.fields.end()) {
            flag_structural(name, "missing");
            continue;
        }
        const auto& candidate_field = candidate_entry->second;
        bool structural = false;
        const auto check = [&] (const bool condition, const char* code) {
            if (!condition) {
                flag_structural(name, code);
                structural = true;
            }
        };
        check(reference_field.dtype == candidate_field.dtype, "dtype");
        check(reference_field.shape == candidate_field.shape, "shape");
        check(reference_field.active_elements == candidate_field.active_elements,
            "extent");
        check(reference_field.valid == candidate_field.valid, "validity");
        check(reference_field.partial_validity
            == candidate_field.partial_validity, "validity_rule");
        check(reference_field.alias_group == candidate_field.alias_group
            && reference_field.alias_relation == candidate_field.alias_relation
            && reference_field.exact_alias_of
                == candidate_field.exact_alias_of, "alias");
        check(reference_field.space == candidate_field.space, "space");
        if (structural)
            continue;
        // The finite-value contract is part of the field contract; a
        // pipeline pair that disagrees is a contract change, and enforcing
        // only the reference would let the other side admit NaN/Inf.
        if (reference_field.finite_required != candidate_field.finite_required)
            throw std::invalid_argument("Pipeline field '"+name
                +"' declares different finite-value contracts across pipelines.");
        if (!reference_field.valid)
            continue;
        std::optional<PipelineComparisonPolicy> override_policy;
        const auto override_entry = field_overrides.find(name);
        if (override_entry != field_overrides.end())
            override_policy = override_entry->second;
        const PipelineResolvedPolicy resolved = resolve_pipeline_field_policy(
            reference_field, backend, policy, override_policy);
        const PipelineResolvedPolicy candidate_resolved
            = resolve_pipeline_field_policy(
                candidate_field, backend, policy, override_policy);
        if (candidate_resolved.exact != resolved.exact
            || candidate_resolved.atol != resolved.atol
            || candidate_resolved.rtol != resolved.rtol
            || candidate_resolved.max_ulp != resolved.max_ulp)
            throw std::invalid_argument("Pipeline field '"+name
                +"' declares different numerical policies across pipelines.");
        const DevicePolicy device_policy{
            resolved.atol, resolved.rtol, resolved.bitwise, resolved.exact,
            reference_field.finite_required || candidate_field.finite_required,
            resolved.max_ulp.has_value(),
            resolved.max_ulp.value_or(0.0), resolved.ulp_advisory};
        const Accumulator accumulator = compare_field_payload(
            reference_field, candidate_field, device_policy, scratch);
        PipelineFieldReport field_report;
        field_report.name = name;
        field_report.dtype = reference_field.dtype;
        field_report.determinism = reference_field.determinism;
        field_report.compared = true;
        field_report.compared_elements = accumulator.compared;
        field_report.policy = resolved;
        field_report.first_mismatch_index = accumulator.first_fail;
        field_report.first_reference = accumulator.fail_reference;
        field_report.first_candidate = accumulator.fail_candidate;
        field_report.mismatch_count = accumulator.mismatch_count;
        field_report.max_abs_error = accumulator.max_abs;
        field_report.max_abs_reference = accumulator.max_abs_reference;
        field_report.max_rel_error = accumulator.max_rel;
        field_report.bitwise_drift = accumulator.drift_count != 0;
        field_report.bitwise_drift_count = accumulator.drift_count;
        field_report.first_bitwise_drift_index = accumulator.first_drift;
        field_report.ulp_excess_count = accumulator.ulp_excess;
        field_report.max_ulp_distance = accumulator.max_ulp;
        field_report.first_nonfinite_index = accumulator.first_nonfinite;
        field_report.policy_failed = accumulator.mismatch_count != 0;
        report.fields.push_back(std::move(field_report));
    }
    for (const auto& entry : development.fields) {
        const std::string& name = entry.first;
        if (!selected_field(name))
            continue;
        if (reference.fields.find(name) == reference.fields.end())
            flag_structural(name, "extra");
    }
    // Alias topology must agree structurally (group membership and relation),
    // never by raw cross-pipeline pointer equality.
    const auto reference_groups = alias_groups(reference);
    const auto development_groups = alias_groups(development);
    for (const auto& [group, members] : reference_groups) {
        const auto candidate_group = development_groups.find(group);
        if (candidate_group == development_groups.end()) {
            for (const auto& member : members)
                if (selected_field(member))
                    flag_structural(member, "alias");
            continue;
        }
        for (const auto& member : members)
            if (selected_field(member) && candidate_group->second.count(member) == 0)
                flag_structural(member, "alias");
        for (const auto& member : candidate_group->second)
            if (selected_field(member) && members.count(member) == 0)
                flag_structural(member, "alias");
    }
    for (const auto& [group, members] : development_groups)
        if (reference_groups.find(group) == reference_groups.end())
            for (const auto& member : members)
                if (selected_field(member))
                    flag_structural(member, "alias");
    report.coverage_reduced = !selected.empty()
        && static_cast<std::int64_t>(selected.size()) < common_valid_fields;
    for (const auto& field_report : report.fields)
        if (field_report.policy_failed)
            report.failing_fields.push_back(field_report.name);
    sort_unique(report.structural_errors);
    sort_unique(report.failing_fields);
    report.ok = report.structural_errors.empty()
        && report.failing_fields.empty();
    report.device_to_host_bytes = scratch.transferred_bytes;
    return report;
}

std::vector<std::string> verify_pipeline_transition(
    const PipelineStateView& before, const PipelineStateView& after,
    const PipelineTransition& transition)
{
    validate_state(before);
    validate_state(after);
    validate_transition(transition);
    std::set<std::string> violations;
    const auto flag = [&] (const std::string& name, const char* code) {
        violations.insert(name+":"+code);
    };
    // Read-only members of an exact alias group whose peer is mutable follow
    // the declared in-place overwrite; only their guards and tails stay fixed.
    std::set<std::string> mutable_alias_groups;
    for (const auto& [name, field] : before.fields) {
        const std::string* const role = access_role(transition, name);
        if (role == nullptr || !role_is_mutable(*role))
            continue;
        if (!field.alias_group.empty()
            && field.alias_relation == "exact")
            mutable_alias_groups.insert(field.alias_group);
    }
    DeviceScratch scratch;
    std::map<std::string, PipelineFieldSignature> before_signatures;
    std::map<std::string, PipelineFieldSignature> after_signatures;
    const auto signature_of = [&] (const PipelineFieldView& field,
        std::map<std::string, PipelineFieldSignature>& cache)
        -> const PipelineFieldSignature& {
        const auto found = cache.find(field.name);
        if (found != cache.end())
            return found->second;
        return cache.emplace(field.name, field_signature(field, scratch))
            .first->second;
    };
    for (const auto& [name, before_field] : before.fields) {
        const std::string* const role = access_role(transition, name);
        if (role == nullptr || *role == "unused")
            continue;
        const auto after_entry = after.fields.find(name);
        if (after_entry == after.fields.end()) {
            flag(name, "presence");
            continue;
        }
        const auto& after_field = after_entry->second;
        const bool fixed_logical_extent = !role_is_mutable(*role);
        if (before_field.dtype != after_field.dtype
            || (fixed_logical_extent
                && (before_field.shape != after_field.shape
                    || before_field.active_elements
                        != after_field.active_elements))
            || before_field.capacity_elements != after_field.capacity_elements
            || field_stride_bytes(before_field) != field_stride_bytes(after_field)
            || before_field.leading_guard_elements
                != after_field.leading_guard_elements
            || before_field.trailing_guard_elements
                != after_field.trailing_guard_elements
            || before_field.space != after_field.space) {
            flag(name, "integrity");
            continue;
        }
        if (before_field.valid != after_field.valid) {
            if (!before_field.valid && after_field.valid
                && role_is_mutable(*role))
                continue;
            flag(name, "validity");
            continue;
        }
        if (!before_field.valid)
            continue;
        if (before_field.alias_group != after_field.alias_group
            || before_field.alias_relation != after_field.alias_relation
            || before_field.exact_alias_of != after_field.exact_alias_of)
            flag(name, "alias");
        require_kokkos(before_field);
        const bool device = before_field.space == PipelineMemorySpace::device;
        const std::int64_t stride = static_cast<std::int64_t>(
            field_stride_bytes(before_field));
        const std::int64_t retained_offset_bytes
            = std::max(before_field.active_elements,
                after_field.active_elements)*stride;
        const std::int64_t capacity_bytes
            = before_field.capacity_elements*stride;
        const std::int64_t leading_bytes
            = before_field.leading_guard_elements*stride;
        const std::int64_t trailing_bytes
            = before_field.trailing_guard_elements*stride;
        const auto regions_equal = [&] (const PipelineFieldView& first,
            const PipelineFieldView& second, const std::int64_t offset,
            const std::int64_t bytes) {
            // Never form an offset into a null owner, including for a
            // zero-length region: validation only permits a null data pointer
            // for a true-empty view, and that view exposes no bytes here.
            if (bytes <= 0)
                return true;
            if (first.data == nullptr || second.data == nullptr)
                return false;
            return byte_regions_equal(
                static_cast<const char*>(first.data)+offset,
                static_cast<const char*>(second.data)+offset, bytes, device,
                scratch);
        };
        const auto guard_intact = [&] (const PipelineFieldView& field,
            const std::int64_t offset, const std::int64_t bytes,
            const std::optional<std::uint8_t>& canary) {
            if (bytes <= 0 || !canary)
                return true;
            if (field.data == nullptr)
                return false;
            return region_is_canary(field, offset, bytes, *canary, scratch);
        };
        const auto leading_before = guard_intact(
            before_field, -leading_bytes, leading_bytes,
            before_field.leading_canary);
        const auto leading_after = guard_intact(
            after_field, -leading_bytes, leading_bytes,
            after_field.leading_canary);
        const auto trailing_before = guard_intact(
            before_field, capacity_bytes, trailing_bytes,
            before_field.trailing_canary);
        const auto trailing_after = guard_intact(
            after_field, capacity_bytes, trailing_bytes,
            after_field.trailing_canary);
        const bool leading_preserved = regions_equal(
            before_field, after_field, -leading_bytes, leading_bytes);
        const bool trailing_preserved = regions_equal(
            before_field, after_field, capacity_bytes, trailing_bytes);
        if (!(leading_before && leading_after && trailing_before
                && trailing_after && leading_preserved && trailing_preserved))
            flag(name, "guard");
        // Everything outside both active logical regions is layout state,
        // never payload. A mutable buffer may change logical extents; storage
        // beyond the larger active extent must still be preserved.
        if (!regions_equal(before_field, after_field, retained_offset_bytes,
                capacity_bytes-retained_offset_bytes))
            flag(name, "logical_tail");
        if (*role == "read_only") {
            const bool follows_mutable_alias
                = !before_field.alias_group.empty()
                && mutable_alias_groups.count(before_field.alias_group) != 0;
            if (!follows_mutable_alias) {
                const auto& before_signature = signature_of(
                    before_field, before_signatures);
                const auto& after_signature = signature_of(
                    after_field, after_signatures);
                if (before_signature.elements != after_signature.elements
                    || before_signature.sum0 != after_signature.sum0
                    || before_signature.sum1 != after_signature.sum1)
                    flag(name, "read_only_mutation");
            }
        }
        if (role_is_mutable(*role) && before_field.nonzero_required
            && !field_has_nonzero(before_field, scratch))
            flag(name, "nonzero");
    }
    for (const auto& entry : after.fields) {
        const std::string* const role = access_role(transition, entry.first);
        if (role == nullptr || *role == "unused")
            continue;
        if (before.fields.find(entry.first) == before.fields.end())
            flag(entry.first, "presence");
    }
    // Alias content and exact-alias storage identity hold inside each state.
    for (const auto& [name, field] : before.fields) {
        const auto after_entry = after.fields.find(name);
        if (after_entry == after.fields.end() || !field.valid
            || !after_entry->second.valid)
            continue;
        if (!field.exact_alias_of.empty()) {
            const auto peer = before.fields.find(field.exact_alias_of);
            const auto after_peer = after.fields.find(field.exact_alias_of);
            if (peer != before.fields.end()) {
                if (field.data != peer->second.data
                    || field_stride_bytes(field)
                        != field_stride_bytes(peer->second)) {
                    flag(name, "alias");
                    flag(peer->first, "alias");
                }
                if (!alias_content_matches(field, peer->second, scratch)) {
                    flag(name, "alias");
                    flag(peer->first, "alias");
                }
            }
            if (after_peer != after.fields.end()
                && (after_entry->second.data != after_peer->second.data
                    || field_stride_bytes(after_entry->second)
                        != field_stride_bytes(after_peer->second)
                    || !alias_content_matches(after_entry->second,
                        after_peer->second, scratch))) {
                flag(name, "alias");
                flag(after_peer->first, "alias");
            }
        }
    }
    // Exact alias groups must hold one logical payload per state.
    const auto check_exact_group_content = [&] (const PipelineStateView& state,
        const std::map<std::string, std::set<std::string>>& groups) {
        for (const auto& [group, members] : groups) {
            const auto first = state.fields.find(*members.begin());
            if (first == state.fields.end() || !first->second.valid
                || first->second.alias_relation != "exact")
                continue;
            for (auto member = std::next(members.begin());
                 member != members.end(); ++member) {
                const auto field = state.fields.find(*member);
                if (field == state.fields.end() || !field->second.valid)
                    continue;
                if (!alias_content_matches(first->second, field->second,
                        scratch)) {
                    flag(first->first, "alias");
                    flag(*member, "alias");
                }
            }
        }
    };
    check_exact_group_content(before, alias_groups(before));
    check_exact_group_content(after, alias_groups(after));
    std::vector<std::string> result(violations.begin(), violations.end());
    sort_unique(result);
    return result;
}

} // namespace symmetrix::pipeline_state
