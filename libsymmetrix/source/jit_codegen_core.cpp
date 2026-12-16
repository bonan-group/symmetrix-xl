#include "jit_codegen_core.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>

namespace symmetrix::codegen {

namespace {

// ---------------------------------------------------------------------------
// Python float repr (json.dumps float rendering)
//
// Python renders finite doubles with float.__repr__: the shortest decimal
// string that round-trips, fixed notation for 1e-4 <= |x| < 1e16 and
// exponential notation (>= 2 exponent digits) otherwise. Which digits count
// as shortest is CPython's rule - among the decimals that round-trip, the one
// nearest the value, correctly rounded - and `std::to_chars` implements that
// rule directly (Ryu).
//
// The retired `%.*g` probe below instead searches the correctly rounded
// *prefixes* of the value and asks `strtod` which of them still round-trips.
// That search is not guaranteed to reach repr's digits, and it is only as
// reproducible as the printf/strtod pair that answers it. Measured
// (2026-12-02): the pre-`to_chars` build spelled 2^-140 with seventeen
// digits, `7.1746481373430634e-43`, where CPython prints the sixteen-digit
// `7.174648137343064e-43` - so the canonical text, and every digest built
// from it, disagreed with `json.dumps`. `std::to_chars` reproduces CPython
// exactly on that value and on the 20,000-value corpus in
// `test_cpp_codegen_core.py`.
// ---------------------------------------------------------------------------

char lower_hex_digit(unsigned value)
{
    static constexpr char digits[] = "0123456789abcdef";
    return digits[value & 0xf];
}

// Parses the %.{precision}g output produced by snprintf into (digits, decpt)
// with value == 0.<digits> * 10^decpt.
void parse_g_output(const char* text, std::string& digits, int& decpt)
{
    const char* cursor = text;
    if (*cursor == '+' || *cursor == '-')
        ++cursor;
    const char* exponent = nullptr;
    int exponent_value = 0;
    int point_index = 0;
    bool saw_point = false;
    for (; *cursor != '\0'; ++cursor) {
        if (*cursor == 'e' || *cursor == 'E') {
            exponent = cursor + 1;
            exponent_value = static_cast<int>(std::strtol(exponent, nullptr, 10));
            break;
        }
        if (*cursor == '.') {
            saw_point = true;
            point_index = static_cast<int>(digits.size());
            continue;
        }
        digits.push_back(*cursor);
    }
    if (!saw_point)
        point_index = static_cast<int>(digits.size());
    decpt = point_index + exponent_value;
    const auto first_significant = digits.find_first_not_of('0');
    if (first_significant == std::string::npos) {
        digits = "0";
        decpt = 1;
        return;
    }
    digits.erase(0, first_significant);
    decpt -= static_cast<int>(first_significant);
}

// The notation rule, applied to `digits`/`decpt` from either digit source.
std::string format_shortest_digits(
    bool negative, const std::string& digits, int decpt)
{
    std::string out;
    if (negative)
        out.push_back('-');
    const auto append_exponent = [&out](int exponent) {
        out.push_back('e');
        const int magnitude = exponent < 0 ? -exponent : exponent;
        out.push_back(exponent < 0 ? '-' : '+');
        if (magnitude < 10)
            out.push_back('0');
        out += std::to_string(magnitude);
    };
    if (decpt <= -4 || decpt > 16) {
        out.push_back(digits[0]);
        if (digits.size() > 1) {
            out.push_back('.');
            out += digits.substr(1);
        }
        append_exponent(decpt - 1);
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-decpt), '0');
        out += digits;
    } else if (static_cast<std::size_t>(decpt) >= digits.size()) {
        out += digits;
        out.append(static_cast<std::size_t>(decpt) - digits.size(), '0');
        out += ".0";
    } else {
        out += digits.substr(0, static_cast<std::size_t>(decpt));
        out.push_back('.');
        out += digits.substr(static_cast<std::size_t>(decpt));
    }
    return out;
}

// The retired probe: the shortest round-trip digit string found with the
// classic minimal-`%.*g` scan. Retained as a second digit source that
// `canonical_json_reference` exposes, so the production emitter can be
// checked against an independent search over ordinary values. It is not an
// oracle for the class described above (see the section comment), which is
// why the repr contract itself is what `test_cpp_codegen_core.py` pins.
std::string python_repr_double_probe(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("value must not contain non-finite numbers");

    char buffer[64];
    int precision = 1;
    for (; precision < 17; ++precision) {
        std::snprintf(buffer, sizeof(buffer), "%.*g", precision, value);
        if (std::strtod(buffer, nullptr) == value)
            break;
    }
    if (precision == 17)
        std::snprintf(buffer, sizeof(buffer), "%.17g", value);

    std::string digits;
    int decpt = 0;
    parse_g_output(buffer, digits, decpt);
    return format_shortest_digits(buffer[0] == '-', digits, decpt);
}

// Floating-point `to_chars` arrived in libstdc++ 11 and libc++ 14, but both
// keep `__cpp_lib_to_chars` at its integral-only value (`201611`) long after,
// so the library release, not that macro alone, decides which path compiles.
#if !defined(__cpp_lib_to_chars)
#define SYMMETRIX_HAS_FLOAT_TO_CHARS 0
#elif defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE < 11
#define SYMMETRIX_HAS_FLOAT_TO_CHARS 0
#elif defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 14000
#define SYMMETRIX_HAS_FLOAT_TO_CHARS 0
#elif !defined(_GLIBCXX_RELEASE) && !defined(_LIBCPP_VERSION)
#define SYMMETRIX_HAS_FLOAT_TO_CHARS 0
#else
#define SYMMETRIX_HAS_FLOAT_TO_CHARS 1
#endif

// The production digit source: `std::to_chars` renders the shortest
// round-trip digits (Ryu) in one call, where the probe spends up to seventeen
// `snprintf`+`strtod` pairs per number.
//
// The scientific formatter is the one that matches CPython. The default
// (general) overload picks its notation by the shortest digit count, so a
// large integral-valued double comes back as its full exact integer:
// `9.0862430688522387456e19` for a value CPython writes `9.086243068852239e+19`.
// Scientific always yields the minimal digit string, and `parse_g_output` plus
// `format_shortest_digits` then apply CPython's `%g` notation rule.
std::string python_repr_double(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("value must not contain non-finite numbers");

#if SYMMETRIX_HAS_FLOAT_TO_CHARS
    char buffer[64];
    const auto converted = std::to_chars(
        buffer, buffer + sizeof(buffer) - 1, value,
        std::chars_format::scientific);
    if (converted.ec != std::errc())
        throw std::invalid_argument("value must be a representable double");
    *converted.ptr = '\0';

    std::string digits;
    int decpt = 0;
    parse_g_output(buffer, digits, decpt);
    return format_shortest_digits(buffer[0] == '-', digits, decpt);
#else
    // A standard library without floating-point `to_chars`: the retired prefix
    // search is the same contract (shortest round-trip digits) at a query per
    // digit.
    return python_repr_double_probe(value);
#endif
}

// ---------------------------------------------------------------------------
// Python json string escaping (ensure_ascii=True)
//
// Python's C encoder escapes control characters (with \b \t \n \f \r short
// forms), quote, backslash, and DEL; every other non-ASCII code point becomes
// \uXXXX (lowercase hex), astral code points become UTF-16 surrogate pairs.
// ---------------------------------------------------------------------------

void append_unicode_escape(std::string& out, std::uint32_t code_point)
{
    out += "\\u";
    out.push_back(lower_hex_digit(code_point >> 12));
    out.push_back(lower_hex_digit(code_point >> 8));
    out.push_back(lower_hex_digit(code_point >> 4));
    out.push_back(lower_hex_digit(code_point));
}

void append_escaped_string(std::string& out, const std::string& value)
{
    out.push_back('"');
    std::size_t index = 0;
    const std::size_t size = value.size();
    while (index < size) {
        const auto byte = static_cast<unsigned char>(value[index]);
        if (byte < 0x20 || byte == 0x7f) {
            switch (byte) {
                case '\b':
                    out += "\\b";
                    break;
                case '\t':
                    out += "\\t";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                case '\f':
                    out += "\\f";
                    break;
                case '\r':
                    out += "\\r";
                    break;
                default:
                    out += "\\u00";
                    out.push_back(lower_hex_digit(byte >> 4));
                    out.push_back(lower_hex_digit(byte));
                    break;
            }
            ++index;
        } else if (byte == '"' || byte == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(byte));
            ++index;
        } else if (byte < 0x80) {
            out.push_back(static_cast<char>(byte));
            ++index;
        } else {
            unsigned length = 0;
            std::uint32_t code_point = 0;
            if ((byte & 0xE0) == 0xC0) {
                length = 2;
                code_point = byte & 0x1F;
            } else if ((byte & 0xF0) == 0xE0) {
                length = 3;
                code_point = byte & 0x0F;
            } else if ((byte & 0xF8) == 0xF0) {
                length = 4;
                code_point = byte & 0x07;
            } else
                throw std::invalid_argument(
                    "value contains invalid UTF-8 text");
            if (index + length > size)
                throw std::invalid_argument(
                    "value contains truncated UTF-8 text");
            for (unsigned continuation = 1; continuation < length;
                 ++continuation) {
                const auto continuation_byte =
                    static_cast<unsigned char>(value[index + continuation]);
                if ((continuation_byte & 0xC0) != 0x80)
                    throw std::invalid_argument(
                        "value contains invalid UTF-8 text");
                code_point = (code_point << 6) | (continuation_byte & 0x3F);
            }
            index += length;
            if (code_point >= 0x10000) {
                code_point -= 0x10000;
                append_unicode_escape(out, 0xD800 + (code_point >> 10));
                append_unicode_escape(out, 0xDC00 + (code_point & 0x3FF));
            } else
                append_unicode_escape(out, code_point);
        }
    }
    out.push_back('"');
}

// Emission styles:
//   canonical     — separators "," and ":" (jit._canonical_json).
//   python_compact— Python json.dumps default: separators ", " and ": ".
//   python_indent — Python json.dumps(indent=N): ",\n" item separator,
//                   ": " key separator, nested indentation, empty
//                   containers rendered as "{}"/"[]", exactly like CPython.
enum class EmitStyle { canonical, python_compact, python_indent };

// Which digit source renders floats: the production `std::to_chars` path, or
// the retired `snprintf`+`strtod` probe that `canonical_json_reference`
// exposes for tests.
enum class FloatDigits { to_chars, probe };

void emit_json(
    std::string& out, const nlohmann::json& value, EmitStyle style,
    int indent_width, std::size_t depth,
    FloatDigits digits_source = FloatDigits::to_chars)
{
    const bool indented = style == EmitStyle::python_indent;
    const auto open_indent = [&out, indented, indent_width, depth] {
        if (indented)
            out.append((depth + 1) * static_cast<std::size_t>(indent_width),
                       ' ');
    };
    const auto close_indent = [&out, indented, indent_width, depth] {
        if (indented)
            out.append(depth * static_cast<std::size_t>(indent_width), ' ');
    };
    const auto item_separator = [&out, style, indented] {
        if (indented) {
            out.push_back(',');
            out.push_back('\n');
        } else if (style == EmitStyle::python_compact) {
            out += ", ";
        } else {
            out.push_back(',');
        }
    };
    const auto key_separator = [&out, style] {
        out.push_back(':');
        if (style != EmitStyle::canonical)
            out.push_back(' ');
    };

    switch (value.type()) {
        case nlohmann::json::value_t::null:
            out += "null";
            break;
        case nlohmann::json::value_t::boolean:
            out += value.get<bool>() ? "true" : "false";
            break;
        case nlohmann::json::value_t::number_integer:
            out += std::to_string(value.get<long long>());
            break;
        case nlohmann::json::value_t::number_unsigned:
            out += std::to_string(value.get<unsigned long long>());
            break;
        case nlohmann::json::value_t::number_float:
            out += digits_source == FloatDigits::probe
                ? python_repr_double_probe(value.get<double>())
                : python_repr_double(value.get<double>());
            break;
        case nlohmann::json::value_t::string:
            append_escaped_string(out, value.get_ref<const std::string&>());
            break;
        case nlohmann::json::value_t::array: {
            if (value.empty()) {
                out += "[]";
                break;
            }
            out.push_back('[');
            if (indented)
                out.push_back('\n');
            bool first = true;
            for (const auto& element : value) {
                if (!first)
                    item_separator();
                first = false;
                open_indent();
                emit_json(out, element, style, indent_width, depth + 1,
                          digits_source);
            }
            if (indented)
                out.push_back('\n');
            close_indent();
            out.push_back(']');
            break;
        }
        case nlohmann::json::value_t::object: {
            // nlohmann::json objects are std::map-ordered: byte-ascending key
            // order, which equals Python's sort_keys code-point order for
            // UTF-8 keys.
            if (value.empty()) {
                out += "{}";
                break;
            }
            out.push_back('{');
            if (indented)
                out.push_back('\n');
            bool first = true;
            for (auto iterator = value.begin(); iterator != value.end();
                 ++iterator) {
                if (!first)
                    item_separator();
                first = false;
                open_indent();
                append_escaped_string(out, iterator.key());
                key_separator();
                emit_json(out, iterator.value(), style, indent_width,
                          depth + 1, digits_source);
            }
            if (indented)
                out.push_back('\n');
            close_indent();
            out.push_back('}');
            break;
        }
        default:
            throw std::invalid_argument(
                "value contains unsupported JSON type");
    }
}

bool is_lowercase_digest(std::string_view value)
{
    if (value.size() != 64)
        return false;
    for (const char character : value) {
        const auto digit = static_cast<unsigned char>(character);
        if (!((digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f')))
            return false;
    }
    return true;
}

bool is_hex32(std::string_view value)
{
    if (value.size() != 32)
        return false;
    for (const char character : value) {
        const auto digit = static_cast<unsigned char>(character);
        if (!((digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f')))
            return false;
    }
    return true;
}

// Python: _ARTIFACT_NAME = ^[A-Za-z][A-Za-z0-9_.-]*$ (full match).
bool is_safe_basename(std::string_view name)
{
    if (name.empty())
        return false;
    const auto first = static_cast<unsigned char>(name.front());
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z')))
        return false;
    for (const char character : name.substr(1)) {
        const auto digit = static_cast<unsigned char>(character);
        if (!((digit >= 'A' && digit <= 'Z') || (digit >= 'a' && digit <= 'z')
              || (digit >= '0' && digit <= '9') || digit == '_' || digit == '.'
              || digit == '-'))
            return false;
    }
    return true;
}

std::string_view shared_library_suffix()
{
#if defined(__APPLE__)
    return ".dylib";
#elif defined(_WIN32)
    return ".dll";
#else
    return ".so";
#endif
}

// Python: Path(value).name == value. True exactly when the value has no
// separator and is not one of the special path components.
bool is_plain_basename(const std::string& value)
{
    return value.find('/') == std::string::npos && value != "." && value != "..";
}

std::string read_file_bytes(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("could not read JIT cache entry file");
    std::string contents(
        (std::istreambuf_iterator<char>(stream)),
        std::istreambuf_iterator<char>());
    if (stream.bad())
        throw std::runtime_error("could not read JIT cache entry file");
    return contents;
}

std::string sha256_file(const std::filesystem::path& path)
{
    return sha256_hex(read_file_bytes(path));
}

bool is_string(const nlohmann::json& value)
{
    return value.is_string();
}

bool json_string_equals(const nlohmann::json& value, const std::string& text)
{
    return value.is_string() && value.get_ref<const std::string&>() == text;
}

bool is_string_list(const nlohmann::json& value)
{
    if (!value.is_array())
        return false;
    for (const auto& element : value)
        if (!element.is_string())
            return false;
    return true;
}

bool is_integer(const nlohmann::json& value)
{
    // Booleans are distinct from integers in nlohmann, matching Python's
    // isinstance(value, bool) guard on artifact_size.
    return value.is_number_integer() || value.is_number_unsigned();
}

// Python compares manifest versions with == against an int: True == 1 and
// False == 0 (bool is an int subclass), an exactly integral float (3.0)
// compares equal to 3, and strings/non-integral values never match.
bool json_int_equals(const nlohmann::json& value, long long expected)
{
    if (is_integer(value))
        return value.get<long long>() == expected;
    if (value.is_boolean())
        return (value.get<bool>() ? 1 : 0) == expected;
    if (value.is_number_float()) {
        const double number = value.get<double>();
        return std::isfinite(number) && number == static_cast<double>(expected);
    }
    return false;
}

bool build_identity_matches(
    const nlohmann::json& build, std::string_view schema, int version,
    std::string_view backend, std::string_view translation_unit)
{
    if (!build.is_object())
        return false;
    const auto schema_entry = build.find("schema");
    const auto version_entry = build.find("version");
    const auto backend_entry = build.find("backend");
    const auto unit_entry = build.find("translation_unit");
    if (schema_entry == build.end() || !schema_entry->is_string()
        || schema_entry->get_ref<const std::string&>() != schema)
        return false;
    if (version_entry == build.end()
        || !json_int_equals(*version_entry, version))
        return false;
    if (backend_entry == build.end() || !backend_entry->is_string()
        || backend_entry->get_ref<const std::string&>() != backend)
        return false;
    if (unit_entry == build.end() || !unit_entry->is_string()
        || unit_entry->get_ref<const std::string&>() != translation_unit)
        return false;
    return true;
}

template <std::size_t N>
bool field_set_matches(
    const nlohmann::json& object,
    const std::array<std::string_view, N>& fields)
{
    if (!object.is_object() || object.size() != N)
        return false;
    for (const auto field : fields) {
        if (!object.contains(field))
            return false;
    }
    return true;
}

// Python: set(manifest) == jit._MANIFEST_FIELDS. Exact set equality: this
// target publishes the twelve cache-identity fields, so a provenance block or
// any other extra field is rejected, exactly like validate_jit_manifest.
bool manifest_field_set_matches(const nlohmann::json& object)
{
    return field_set_matches(object, manifest_fields);
}

[[noreturn]] void reject_manifest(const std::string& reason)
{
    throw JitManifestError(reason);
}

} // namespace

std::string canonical_json(const nlohmann::json& value)
{
    std::string out;
    emit_json(out, value, EmitStyle::canonical, 0, 0);
    return out;
}

std::string canonical_json_reference(const nlohmann::json& value)
{
    std::string out;
    emit_json(out, value, EmitStyle::canonical, 0, 0, FloatDigits::probe);
    return out;
}

std::string python_json_dumps(const nlohmann::json& value, int indent)
{
    std::string out;
    if (indent >= 0)
        emit_json(out, value, EmitStyle::python_indent, indent, 0);
    else
        emit_json(out, value, EmitStyle::python_compact, 0, 0);
    return out;
}

std::string python_float_repr(double value)
{
    return python_repr_double(value);
}

std::string c_string(const std::string& value)
{
    std::string out;
    append_escaped_string(out, value);
    return out;
}

std::string c_float(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    std::string text(buffer);
    if (text.find('.') == std::string::npos
        && text.find('e') == std::string::npos
        && text.find('E') == std::string::npos)
        text += ".0";
    return text + "f";
}

std::string sha256_hex(const std::string& bytes)
{
    // sha256::Digest::finish() spells its identity "sha256:<hex>"; every
    // cache/codegen identity here is a bare 64-character digest.
    sha256::Digest digest;
    digest.update(bytes);
    const std::string text = digest.finish();
    static constexpr std::string_view prefix = "sha256:";
    return text.compare(0, prefix.size(), prefix) == 0
        ? text.substr(prefix.size())
        : text;
}

void validate_json_value(const nlohmann::json& value)
{
    switch (value.type()) {
        case nlohmann::json::value_t::number_float:
            if (!std::isfinite(value.get<double>()))
                throw std::invalid_argument(
                    "value must not contain non-finite numbers");
            break;
        case nlohmann::json::value_t::array:
            for (const auto& element : value)
                validate_json_value(element);
            break;
        case nlohmann::json::value_t::object:
            for (auto iterator = value.begin(); iterator != value.end();
                 ++iterator)
                validate_json_value(iterator.value());
            break;
        default:
            break;
    }
}

std::string versioned_artifact_name(
    const std::string& name, const std::optional<std::string>& source_content_sha256)
{
    if (source_content_sha256
        && !is_lowercase_digest(*source_content_sha256))
        throw std::invalid_argument(
            "source_content_sha256 must be a SHA-256 digest");
    std::string versioned = name + "_gen" + std::to_string(jit_generation_version);
    if (source_content_sha256)
        versioned += "_src" + *source_content_sha256;
    return versioned;
}

std::string artifact_filename(const std::string& name)
{
    return artifact_filename(name, std::string(shared_library_suffix()));
}

// Python: jit._artifact_filename(name, suffix) — the explicit-suffix arm the
// in-process compiler adapters use for .cubin/.hsaco artifacts (jit.py:1198).
std::string artifact_filename(const std::string& name, const std::string& suffix)
{
    if (!is_safe_basename(name))
        throw std::invalid_argument("artifact_name must be a safe local basename");
    if (suffix.empty() || suffix.front() != '.')
        throw std::invalid_argument("artifact suffix must be a safe extension");
    if (!is_safe_basename(std::string("artifact") + suffix))
        throw std::invalid_argument("artifact suffix must be a safe extension");
    if (name.size() >= suffix.size()
        && name.compare(name.size() - suffix.size(), suffix.size(), suffix)
            == 0)
        return name;
    return name + suffix;
}

nlohmann::json build_key_inputs(const CacheKeyRequest& request)
{
    if (request.source.empty())
        throw std::invalid_argument(
            "Execution JIT source must be a non-empty string");
    if (request.source_content_sha256
        && !is_lowercase_digest(*request.source_content_sha256))
        throw std::invalid_argument(
            "source_content_sha256 must be a SHA-256 digest");
    validate_json_value(request.abi);
    validate_json_value(request.build);
    validate_json_value(request.compiler);
    validate_json_value(request.cpu);

    nlohmann::json inputs;
    inputs["schema"] = cache_schema;
    inputs["version"] = schema_version;
    inputs["source_content_sha256"] =
        request.source_content_sha256
            ? nlohmann::json(*request.source_content_sha256)
            : nlohmann::json();
    inputs["source_sha256"] = sha256_hex(request.source);
    inputs["abi"] = request.abi;
    inputs["build"] = request.build;
    inputs["compiler"] = request.compiler;
    inputs["cpu"] = request.cpu;
    inputs["cxx_flags"] = request.cxx_flags;
    inputs["jit_generation_version"] = jit_generation_version;
    // An empty suffix selects the platform shared-library extension (the
    // Python default); in-process compiler adapters pass their own
    // (".cubin"), so the keyed artifact name is the filename they publish.
    inputs["artifact"] =
        request.artifact_suffix.empty()
        ? artifact_filename(
              versioned_artifact_name(
                  request.artifact_name, request.source_content_sha256))
        : artifact_filename(
              versioned_artifact_name(
                  request.artifact_name, request.source_content_sha256),
              request.artifact_suffix);
    return inputs;
}

std::string jit_cache_key(const CacheKeyRequest& request)
{
    return sha256_hex(canonical_json(build_key_inputs(request)));
}

std::string generate_publication_id()
{
    // Python uses uuid.uuid4().hex (32 lowercase hex, version-4 and
    // RFC-4122-variant bits set) everywhere a uniqueness tag is needed. The
    // id is drawn fresh from std::random_device per call (getrandom-backed
    // on glibc/Linux): no shared PRNG state, so concurrent callers are safe
    // and ids do not repeat across a process's lifetime. It is a uniqueness
    // tag, not a security token; do not use it as a secret.
    std::random_device device;
    std::array<unsigned char, 16> bytes{};
    for (auto& byte : bytes)
        byte = static_cast<unsigned char>(device());
    bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0f) | 0x40);
    bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3f) | 0x80);
    std::string id;
    id.reserve(32);
    for (const auto byte : bytes) {
        id.push_back(lower_hex_digit(byte >> 4));
        id.push_back(lower_hex_digit(byte));
    }
    return id;
}

nlohmann::json build_manifest(const ManifestRequest& request)
{
    if (!is_hex32(request.publication_id))
        throw std::invalid_argument(
            "publication_id must be 32 lowercase hex characters");
    if (!field_set_matches(request.key_inputs, key_input_fields))
        throw std::invalid_argument("JIT manifest key inputs are invalid");

    nlohmann::json manifest;
    manifest["schema"] = manifest_schema;
    manifest["version"] = schema_version;
    manifest["cache_key"] = request.cache_key;
    manifest["publication_id"] = request.publication_id;
    manifest["key_inputs"] = request.key_inputs;
    manifest["source"] = request.source_name;
    manifest["source_sha256"] = request.key_inputs.at("source_sha256");
    manifest["artifact"] = request.artifact_name;
    manifest["artifact_sha256"] = request.artifact_sha256;
    manifest["artifact_size"] = request.artifact_size;
    manifest["compiler_command"] = request.compiler_command;
    manifest["compiler_options"] = request.compiler_options;
    return manifest;
}

nlohmann::json validate_manifest(
    const std::filesystem::path& entry,
    const std::optional<std::string>& expected_key,
    const std::optional<nlohmann::json>& expected_inputs)
{
    std::error_code error;
    if (std::filesystem::is_symlink(entry, error)
        || !std::filesystem::is_directory(entry, error))
        reject_manifest("JIT cache entry is not a regular directory");

    const auto manifest_path = entry / "manifest.json";
    // Python json.loads rejects a UTF-8 BOM (and any trailing data); the
    // nlohmann stream parser skips a leading BOM and stops at the first
    // value, so read the bytes and parse strictly to stay symmetric.
    std::string manifest_text;
    try {
        manifest_text = read_file_bytes(manifest_path);
    } catch (const std::runtime_error& error) {
        // Python wraps the manifest.json read OSError/JSONDecodeError into
        // JitManifestError (jit.py:1232-1235); read failures of the OTHER
        // entry files below stay OSError-shaped (plain std::runtime_error).
        reject_manifest(
            std::string("could not read JIT manifest: ") + error.what());
    }
    if (manifest_text.size() >= 3
        && static_cast<unsigned char>(manifest_text[0]) == 0xef
        && static_cast<unsigned char>(manifest_text[1]) == 0xbb
        && static_cast<unsigned char>(manifest_text[2]) == 0xbf)
        reject_manifest("could not read JIT manifest: unexpected UTF-8 BOM");
    nlohmann::json manifest;
    try {
        manifest = nlohmann::json::parse(manifest_text);
    } catch (const nlohmann::json::exception& exception) {
        reject_manifest(
            std::string("could not read JIT manifest: ") + exception.what());
    }
    if (!manifest_field_set_matches(manifest))
        reject_manifest("JIT manifest fields do not match schema");

    const auto& schema = manifest.at("schema");
    if (!is_string(schema) || schema.get_ref<const std::string&>() != manifest_schema)
        reject_manifest("JIT manifest schema or version is unsupported");
    if (!json_int_equals(manifest.at("version"), schema_version))
        reject_manifest("JIT manifest schema or version is unsupported");

    const auto& publication_id = manifest.at("publication_id");
    if (!is_string(publication_id)
        || !is_hex32(publication_id.get_ref<const std::string&>()))
        reject_manifest("JIT manifest publication id is invalid");

    const auto& raw_inputs = manifest.at("key_inputs");
    if (!field_set_matches(raw_inputs, key_input_fields))
        reject_manifest("JIT manifest key inputs are invalid");
    try {
        validate_json_value(raw_inputs);
    } catch (const std::invalid_argument& exception) {
        reject_manifest(
            std::string("JIT manifest key inputs are invalid: ")
            + exception.what());
    }
    const std::string calculated_key =
        sha256_hex(canonical_json(raw_inputs));
    const auto& cache_key = manifest.at("cache_key");
    if (!is_string(cache_key)
        || !is_lowercase_digest(cache_key.get_ref<const std::string&>()))
        reject_manifest("manifest cache_key is not a SHA-256 digest");
    if (cache_key.get_ref<const std::string&>() != calculated_key)
        reject_manifest("JIT manifest cache key does not match its inputs");
    if (expected_key && *expected_key != calculated_key)
        reject_manifest("JIT manifest does not match the requested cache key");
    if (expected_inputs && raw_inputs != *expected_inputs)
        reject_manifest("JIT manifest inputs do not match the request");

    const auto& source_name = manifest.at("source");
    const auto& artifact_name = manifest.at("artifact");
    if (!is_string(source_name)
        || !is_plain_basename(source_name.get_ref<const std::string&>()))
        reject_manifest("JIT manifest source is not a basename");
    if (!is_string(artifact_name)
        || !is_plain_basename(artifact_name.get_ref<const std::string&>()))
        reject_manifest("JIT manifest artifact is not a basename");

    const auto& build_identity = raw_inputs.at("build");
    const bool cuda_source = build_identity_matches(
        build_identity, "symmetrix.jit.cuda-build", 1, "cuda", "plugin.cu");
    const bool cuda_module_source = build_identity_matches(
        build_identity, "symmetrix.jit.cuda-module-build", 1, "nvrtc",
        "module.cu");
    const bool hip_module_source = build_identity_matches(
        build_identity, "symmetrix.jit.hip-module-build", 1, "hiprtc",
        "module.hip");
    const char* expected_source_name = "plugin.cpp";
    if (hip_module_source)
        expected_source_name = "module.hip";
    else if (cuda_module_source)
        expected_source_name = "module.cu";
    else if (cuda_source)
        expected_source_name = "plugin.cu";
    if (source_name.get_ref<const std::string&>() != expected_source_name)
        reject_manifest("JIT manifest source name is unsupported");
    if (!json_string_equals(artifact_name, raw_inputs.at("artifact")))
        reject_manifest(
            "JIT manifest artifact does not match its cache-key inputs");

    const auto source_path = entry / source_name.get_ref<const std::string&>();
    const auto artifact_path =
        entry / artifact_name.get_ref<const std::string&>();
    if (std::filesystem::is_symlink(source_path, error)
        || !std::filesystem::is_regular_file(source_path, error))
        reject_manifest("JIT cached source is missing or invalid");
    if (std::filesystem::is_symlink(artifact_path, error)
        || !std::filesystem::is_regular_file(artifact_path, error))
        reject_manifest("JIT cached artifact is missing or invalid");

    const auto& source_digest = manifest.at("source_sha256");
    if (!is_string(source_digest)
        || !is_lowercase_digest(source_digest.get_ref<const std::string&>()))
        reject_manifest("manifest source_sha256 is not a SHA-256 digest");
    const auto& artifact_digest = manifest.at("artifact_sha256");
    if (!is_string(artifact_digest)
        || !is_lowercase_digest(artifact_digest.get_ref<const std::string&>()))
        reject_manifest("manifest artifact_sha256 is not a SHA-256 digest");
    if (!json_string_equals(source_digest, raw_inputs.at("source_sha256"))
        || sha256_file(source_path)
            != source_digest.get_ref<const std::string&>())
        reject_manifest("JIT cached source digest does not match");
    if (sha256_file(artifact_path)
        != artifact_digest.get_ref<const std::string&>())
        reject_manifest("JIT cached artifact digest does not match");

    const auto& artifact_size = manifest.at("artifact_size");
    // Python compares an arbitrary-precision int against st_size, so any
    // value beyond the signed 64-bit range (or nonpositive, or non-integral)
    // is rejected. Unsigned values above LLONG_MAX are rejected explicitly
    // rather than relying on conversion wraparound.
    if (!is_integer(artifact_size)
        || (artifact_size.is_number_unsigned()
            && artifact_size.get<unsigned long long>()
                > static_cast<unsigned long long>(
                    std::numeric_limits<long long>::max()))
        || artifact_size.get<long long>() <= 0)
        reject_manifest("JIT cached artifact size does not match");
    const long long artifact_file_size = static_cast<long long>(
        std::filesystem::file_size(artifact_path, error));
    if (error)
        // Path.stat OSError in Python propagates out of the validator.
        throw std::runtime_error(
            "could not stat JIT cache artifact: " + error.message());
    if (artifact_size.get<long long>() != artifact_file_size)
        reject_manifest("JIT cached artifact size does not match");

    for (const auto field : {"compiler_command", "compiler_options"}) {
        if (!is_string_list(manifest.at(field)))
            reject_manifest("JIT manifest " + std::string(field) + " is invalid");
    }

    return manifest;
}

// ===========================================================================
// M4 Task 1 — shared codegen primitives (byte-neutral Python ports)
// ===========================================================================

namespace {

[[noreturn]] void reject(const std::string& message)
{
    throw std::invalid_argument(message);
}

long long req_int(const nlohmann::json& object, const char* key)
{
    const auto item = object.find(key);
    if (item == object.end() || !item->is_number_integer())
        reject(std::string("missing or non-integer field: ") + key);
    return item->get<long long>();
}

const std::string& req_string(const nlohmann::json& object, const char* key)
{
    const auto item = object.find(key);
    if (item == object.end() || !item->is_string())
        reject(std::string("missing or non-string field: ") + key);
    return item->get_ref<const std::string&>();
}

long long opt_int(const nlohmann::json& object, const char* key, long long fallback)
{
    const auto item = object.find(key);
    if (item == object.end() || item->is_null())
        return fallback;
    if (!item->is_number_integer())
        reject(std::string("non-integer field: ") + key);
    return item->get<long long>();
}

const std::string& opt_string(
    const nlohmann::json& object, const char* key, const std::string& fallback)
{
    static const std::string empty;
    const auto item = object.find(key);
    if (item == object.end() || item->is_null())
        return fallback;
    if (!item->is_string())
        reject(std::string("non-string field: ") + key);
    return item->get_ref<const std::string&>();
}

void replace_all(
    std::string& text, const std::string& from, const std::string& to)
{
    std::size_t index = 0;
    while ((index = text.find(from, index)) != std::string::npos) {
        text.replace(index, from.size(), to);
        index += to.size();
    }
}

void replace_first(
    std::string& text, const std::string& from, const std::string& to)
{
    const auto index = text.find(from);
    if (index != std::string::npos)
        text.replace(index, from.size(), to);
}

bool is_word_byte(char byte)
{
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z')
        || (byte >= '0' && byte <= '9') || byte == '_';
}

// re.sub(r"\bfloat\b", replacement, text): every "float" whose neighboring
// bytes are not word characters.
void word_replace(std::string& text, const std::string& replacement)
{
    static const std::string word = "float";
    std::string out;
    out.reserve(text.size());
    std::size_t index = 0;
    while (index < text.size()) {
        if (text.compare(index, word.size(), word) == 0
            && (index == 0 || !is_word_byte(text[index - 1]))
            && (index + word.size() >= text.size()
                || !is_word_byte(text[index + word.size()]))) {
            out += replacement;
            index += word.size();
        } else {
            out.push_back(text[index]);
            ++index;
        }
    }
    text = std::move(out);
}

// re.fullmatch(r"sm_[1-9][0-9]{0,2}", value) and the compute_ twin.
bool matches_arch(const std::string& value, const char* prefix)
{
    const std::size_t prefix_size = std::strlen(prefix);
    if (value.size() <= prefix_size || value.size() > prefix_size + 3
        || value.compare(0, prefix_size, prefix) != 0)
        return false;
    if (value[prefix_size] < '1' || value[prefix_size] > '9')
        return false;
    for (std::size_t index = prefix_size + 1; index < value.size(); ++index)
        if (value[index] < '0' || value[index] > '9')
            return false;
    return true;
}

bool matches_hex_id(const std::string& value, const char* prefix)
{
    const std::size_t prefix_size = std::strlen(prefix);
    if (value.size() <= prefix_size
        || value.compare(0, prefix_size, prefix) != 0)
        return false;
    for (std::size_t index = prefix_size; index < value.size(); ++index) {
        const char digit = value[index];
        if (!((digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f')))
            return false;
    }
    return true;
}

// re.fullmatch(r"[a-z][a-z0-9_]*[+-]", value). Unlike is_word_byte the middle
// class is lowercase-only: Python's pattern rejects A-Z here, so accepting it
// would let targets the oracle refuses render natively.
bool matches_feature(const std::string& value)
{
    if (value.size() < 2)
        return false;
    if (value.front() < 'a' || value.front() > 'z')
        return false;
    const char last = value.back();
    if (last != '+' && last != '-')
        return false;
    for (std::size_t index = 1; index + 1 < value.size(); ++index) {
        const char byte = value[index];
        if (!((byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9')
              || byte == '_'))
            return false;
    }
    return true;
}

// re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value).
bool matches_c_symbol(const std::string& value)
{
    if (value.empty())
        return false;
    const char first = value.front();
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z')
          || first == '_'))
        return false;
    for (const char byte : value)
        if (!is_word_byte(byte))
            return false;
    return true;
}

bool is_power_of_two(long long value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

std::vector<std::string> split_string(
    const std::string& value, char separator)
{
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const auto index = value.find(separator, start);
        if (index == std::string::npos) {
            parts.push_back(value.substr(start));
            break;
        }
        parts.push_back(value.substr(start, index - start));
        start = index + 1;
    }
    return parts;
}

// re.fullmatch(r"gfx[0-9a-f]+(?::[a-z][a-z0-9_]*[+-])*", value).
bool matches_hip_agent(const std::string& value)
{
    const auto parts = split_string(value, ':');
    if (!matches_hex_id(parts.front(), "gfx"))
        return false;
    for (std::size_t index = 1; index < parts.size(); ++index)
        if (!matches_feature(parts[index]))
            return false;
    return true;
}

nlohmann::json normalize_gpu_target(const nlohmann::json& target)
{
    if (!target.is_object())
        reject("GPU target must be a mapping");
    const long long schema_version = req_int(target, "schema_version");
    const std::string& backend = req_string(target, "backend");
    const std::string& architecture = req_string(target, "architecture");
    const std::string& target_features = req_string(target, "target_features");
    const std::string& compiler_target = req_string(target, "compiler_target");
    const long long subgroup_width = req_int(target, "native_subgroup_width");

    if (schema_version != 1)
        reject("unsupported GPU target schema version");
    std::string normalized_features = target_features;
    std::string normalized_compiler = compiler_target;
    if (backend == "cuda") {
        if (!matches_arch(architecture, "sm_"))
            reject("CUDA architecture must look like 'sm_NN'");
        if (!target_features.empty())
            reject("CUDA target features are not supported");
        if (!matches_arch(compiler_target, "compute_"))
            reject("CUDA compiler target must look like 'compute_NN'");
        if (architecture.substr(3) != compiler_target.substr(8))
            reject("CUDA architecture and compiler target disagree");
    } else if (backend == "hip") {
        if (!matches_hex_id(architecture, "gfx"))
            reject("HIP architecture must look like 'gfxNNN'");
        std::vector<std::string> features;
        for (const auto& item : split_string(target_features, ':'))
            if (!item.empty())
                features.push_back(item);
        for (const auto& item : features)
            if (!matches_feature(item))
                reject("HIP target feature must use a name followed by + or -");
        const auto compiler_parts = split_string(compiler_target, ':');
        auto sorted_features = features;
        auto sorted_compiler = compiler_parts;
        sorted_compiler.erase(sorted_compiler.begin());
        std::sort(sorted_features.begin(), sorted_features.end());
        std::sort(sorted_compiler.begin(), sorted_compiler.end());
        if (compiler_parts.front() != architecture || sorted_compiler != sorted_features)
            reject("HIP compiler target and target features disagree");
        std::sort(features.begin(), features.end());
        features.erase(
            std::unique(features.begin(), features.end()), features.end());
        normalized_features.clear();
        for (std::size_t index = 0; index < features.size(); ++index) {
            if (index)
                normalized_features.push_back(':');
            normalized_features += features[index];
        }
        normalized_compiler = architecture;
        for (const auto& item : features) {
            normalized_compiler.push_back(':');
            normalized_compiler += item;
        }
    } else {
        reject("GPU backend must be 'cuda' or 'hip'");
    }
    if (!is_power_of_two(subgroup_width))
        reject("native subgroup width must be a positive power of two");

    nlohmann::json normalized = nlohmann::json::object();
    normalized["schema_version"] = schema_version;
    normalized["backend"] = backend;
    normalized["architecture"] = architecture;
    normalized["target_features"] = normalized_features;
    normalized["native_subgroup_width"] = subgroup_width;
    normalized["compiler_target"] = normalized_compiler;
    return normalized;
}

nlohmann::json normalize_kernel_schedule(const nlohmann::json& schedule)
{
    if (!schedule.is_object())
        reject("kernel schedule must be a mapping");
    const long long schema_version = req_int(schedule, "schema_version");
    const std::string& edge_strategy = req_string(schedule, "edge_strategy");
    const long long logical = req_int(
        schedule, "edge_logical_subgroup_width");
    const long long forward_threads = req_int(
        schedule, "forward_threads_per_block");
    const long long source_threads = req_int(
        schedule, "source_threads_per_block");
    const long long edge_threads = req_int(schedule, "edge_threads_per_block");
    const long long persistent = req_int(
        schedule, "persistent_blocks_per_compute_unit");
    const long long dynamic_shared = opt_int(
        schedule, "dynamic_shared_memory", 0);
    const std::string& force_reduction = opt_string(
        schedule, "force_reduction", "shared");
    const long long reverse_edge_tile = opt_int(
        schedule, "reverse_edge_tile", 0);

    if (schema_version != 1)
        reject("unsupported kernel schedule schema version");
    if (edge_strategy != "serial" && edge_strategy != "wave")
        reject("edge strategy must be 'serial' or 'wave'");
    for (const long long width :
         {forward_threads, source_threads, edge_threads}) {
        if (width < 1 || width > 1024 || !is_power_of_two(width))
            reject("thread block sizes must be powers of two in [1, 1024]");
    }
    if (logical < 1 || logical > 64 || !is_power_of_two(logical))
        reject("logical subgroup width must be a power of two in [1, 64]");
    if (edge_strategy == "serial" && logical != 1)
        reject("serial edge schedules require logical subgroup width 1");
    if (edge_strategy == "wave" && edge_threads % logical != 0)
        reject("edge block size must be a logical subgroup multiple");
    if (persistent < 1 || persistent > 32)
        reject("persistent blocks per compute unit must be in [1, 32]");
    if (dynamic_shared < 0)
        reject("dynamic shared memory must be non-negative");
    if (force_reduction != "shared" && force_reduction != "warp_atomic")
        reject("force reduction must be 'shared' or 'warp_atomic'");
    if (reverse_edge_tile != 0 && reverse_edge_tile != 32
        && reverse_edge_tile != 64)
        reject("reverse edge tile must be 0, 32, or 64");
    if (reverse_edge_tile != 0 && edge_strategy != "wave")
        reject("reverse edge staging requires a wave edge schedule");

    nlohmann::json normalized = nlohmann::json::object();
    normalized["schema_version"] = schema_version;
    normalized["edge_strategy"] = edge_strategy;
    normalized["edge_logical_subgroup_width"] = logical;
    normalized["forward_threads_per_block"] = forward_threads;
    normalized["source_threads_per_block"] = source_threads;
    normalized["edge_threads_per_block"] = edge_threads;
    normalized["persistent_blocks_per_compute_unit"] = persistent;
    normalized["dynamic_shared_memory"] = dynamic_shared;
    normalized["force_reduction"] = force_reduction;
    normalized["reverse_edge_tile"] = reverse_edge_tile;
    return normalized;
}

nlohmann::json normalize_launch_plan(const nlohmann::json& launch_plan)
{
    if (!launch_plan.is_object())
        reject("launch plan must be a mapping");
    const long long schema_version = req_int(launch_plan, "schema_version");
    const auto& symbols_field = launch_plan.at("exported_symbols");
    const std::string& fused = req_string(
        launch_plan, "fused_reverse_symbol");
    const auto& launches_field = launch_plan.find("ordered_launches");
    const long long dynamic_shared = opt_int(
        launch_plan, "dynamic_shared_memory", 0);

    if (schema_version != 2)
        reject("unsupported launch-plan schema version");
    if (!symbols_field.is_array() || symbols_field.size() != 3)
        reject("launch plan requires three exported symbols");
    std::vector<std::string> symbols;
    for (const auto& item : symbols_field) {
        if (!item.is_string())
            reject("launch plan requires three exported symbols");
        symbols.push_back(item.get<std::string>());
    }
    symbols.push_back(fused);
    std::vector<std::string> unique = symbols;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    if (unique.size() != 4
 || std::any_of(
            symbols.begin(), symbols.end(),
            [](const std::string& symbol) { return !matches_c_symbol(symbol); }))
        reject("launch plan requires four distinct C symbols");
    std::vector<std::string> launches;
    if (launches_field != launch_plan.end() && !launches_field->is_null()) {
        if (!launches_field->is_array())
            reject("fused R1 launch order must be forward/reverse_fused");
        for (const auto& item : *launches_field) {
            if (!item.is_string())
                reject("fused R1 launch order must be forward/reverse_fused");
            launches.push_back(item.get<std::string>());
        }
    } else {
        launches = {"forward", "reverse_fused"};
    }
    if (launches != std::vector<std::string>({"forward", "reverse_fused"}))
        reject("fused R1 launch order must be forward/reverse_fused");
    if (dynamic_shared < 0)
        reject("dynamic shared memory must be non-negative");

    nlohmann::json normalized = nlohmann::json::object();
    normalized["schema_version"] = schema_version;
    normalized["exported_symbols"] = std::vector<std::string>(
        symbols.begin(), symbols.begin() + 3);
    normalized["fused_reverse_symbol"] = fused;
    normalized["ordered_launches"] = launches;
    normalized["dynamic_shared_memory"] = dynamic_shared;
    return normalized;
}

constexpr std::string_view rtc_type_shim =
    "typedef signed int int32_t;\n"
    "typedef unsigned int uint32_t;\n"
    "typedef signed long long int64_t;\n"
    "namespace std {\n"
    "using ::int32_t;\n"
    "using ::uint32_t;\n"
    "using ::int64_t;\n"
    "using size_t = decltype(sizeof(0));\n"
    "}";

// re.sub(r"^SYMMETRIX_[A-Z0-9_]+_EXPORT\n[^;]*;\n?", "", text, MULTILINE).
void drop_export_declarations(std::string& text)
{
    const auto is_class_byte = [](char byte) {
        return (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9')
            || byte == '_';
    };
    std::size_t index = 0;
    while ((index = text.find("SYMMETRIX_", index)) != std::string::npos) {
        const std::size_t line_start = index;
        if (line_start != 0 && text[line_start - 1] != '\n') {
            ++index;
            continue;
        }
        const auto eol = text.find('\n', line_start);
        if (eol == std::string::npos)
            break;
        // The line must be exactly SYMMETRIX_ + [A-Z0-9_]+ + _EXPORT; the
        // fixed literal pins the match (regex greedy backtracking has a
        // unique outcome), so verify the prefix and the suffix directly.
        const std::size_t export_start = eol - 7;
        if (eol + 1 < line_start + std::strlen("SYMMETRIX_") + 1 + 7
            || export_start <= line_start + std::strlen("SYMMETRIX_")
            || text.compare(export_start, 7, "_EXPORT") != 0) {
            index = eol;
            continue;
        }
        bool prefix_ok = true;
        for (std::size_t cursor = line_start + std::strlen("SYMMETRIX_");
             cursor < export_start; ++cursor)
            if (!is_class_byte(text[cursor])) {
                prefix_ok = false;
                break;
            }
        if (!prefix_ok) {
            index = eol;
            continue;
        }
        // [^;]*; swallows everything (including newlines) to the first
        // semicolon, plus at most one trailing newline.
        const auto semicolon = text.find(';', eol);
        if (semicolon == std::string::npos)
            break;
        std::size_t stop = semicolon + 1;
        if (stop < text.size() && text[stop] == '\n')
            ++stop;
        text.erase(line_start, stop - line_start);
        index = line_start;
    }
}

} // namespace

nlohmann::json precision_spec(const std::string& precision)
{
    nlohmann::json spec = nlohmann::json::object();
    if (precision == "float32") {
        spec["cpp"] = "float";
        spec["suffix"] = "f32";
        spec["scalar_kind"] = 1;
        spec["scalar_size"] = 4;
        spec["host_scalar_macro"] = "SYMMETRIX_JIT_HOST_SCALAR_FLOAT32_V2";
        spec["cuda_scalar_macro"] = "SYMMETRIX_JIT_CUDA_SCALAR_FLOAT32_V2";
    } else if (precision == "float64") {
        spec["cpp"] = "double";
        spec["suffix"] = "f64";
        spec["scalar_kind"] = 2;
        spec["scalar_size"] = 8;
        spec["host_scalar_macro"] = "SYMMETRIX_JIT_HOST_SCALAR_FLOAT64_V2";
        spec["cuda_scalar_macro"] = "SYMMETRIX_JIT_CUDA_SCALAR_FLOAT64_V2";
    } else {
        reject(
            "Execution plugin precision must be 'float32' or 'float64'");
    }
    return spec;
}

std::string cpp_float(const std::string& repr)
{
    return "float(" + repr + ")";
}

std::string cpp_scalar(const std::string& repr, const std::string& scalar_type)
{
    return scalar_type + "(" + repr + ")";
}

std::string mh1_cpp_float(const std::string& repr)
{
    return "static_cast<float>(" + repr + ")";
}

std::string scalar_pointer(
    const std::string& field, const std::string& scalar_type, bool opaque)
{
    if (opaque)
        return "static_cast<const " + scalar_type + "*>(" + field + ")";
    return field;
}

std::string mutable_scalar_pointer(
    const std::string& field, const std::string& scalar_type, bool opaque)
{
    if (opaque)
        return "static_cast<" + scalar_type + "*>(" + field + ")";
    return field;
}

long long staged_reverse_shared_memory_bytes(
    long long tile, long long edge_harmonics, long long, long long,
    long long scalar_size)
{
    // Static shared workspace, used for fail-closed staged admission
    // (source_harmonics and channels deliberately unused, as in Python).
    return tile * (4 * 4 + (4 + 4 * edge_harmonics) * scalar_size);
}

int gpu_scalar_size(const std::string& precision)
{
    if (precision == "float32")
        return 4;
    if (precision == "float64")
        return 8;
    reject("MH1 GPU module precision must be 'float32' or 'float64'");
}

nlohmann::json gpu_launch_plan(
    const std::string& backend, const std::string& artifact_kind)
{
    long long version;
    std::vector<std::string> symbols(3);
    std::string fused;
    if (backend == "cuda") {
        version = 2;
    } else if (backend == "hip") {
        version = 1;
    } else {
        reject("GPU backend must be 'cuda' or 'hip'");
    }
    if (artifact_kind == "module") {
        const std::string phases[3] = {"forward", "source", "edge"};
        for (int index = 0; index < 3; ++index)
            symbols[index] =
                "symmetrix_factorized_" + phases[index] + "_v"
                + std::to_string(version);
        fused = "symmetrix_factorized_reverse_fused_v" + std::to_string(version);
    } else if (artifact_kind == "plugin") {
        symbols = {"r1_forward_kernel", "r1_source_kernel", "r1_edge_kernel"};
        fused = "r1_reverse_fused_kernel";
    } else {
        reject("GPU artifact kind must be 'plugin' or 'module'");
    }
    nlohmann::json plan = nlohmann::json::object();
    plan["schema_version"] = 2;
    plan["exported_symbols"] = symbols;
    plan["fused_reverse_symbol"] = fused;
    plan["ordered_launches"] = {"forward", "reverse_fused"};
    plan["dynamic_shared_memory"] = 0;
    return plan;
}

std::string gpu_target_canonical_json(const nlohmann::json& target)
{
    return canonical_json(normalize_gpu_target(target));
}

std::string kernel_schedule_canonical_json(const nlohmann::json& schedule)
{
    return canonical_json(normalize_kernel_schedule(schedule));
}

std::string launch_plan_canonical_json(const nlohmann::json& launch_plan)
{
    return canonical_json(normalize_launch_plan(launch_plan));
}

std::string gpu_codegen_identity(
    const nlohmann::json& program, const nlohmann::json& target,
    const nlohmann::json& schedule, const nlohmann::json& launch_plan)
{
    const nlohmann::json normalized_target = normalize_gpu_target(target);
    const nlohmann::json normalized_schedule =
        normalize_kernel_schedule(schedule);
    const nlohmann::json normalized_plan = normalize_launch_plan(launch_plan);

    const std::string& backend = normalized_target.at("backend").get_ref<const std::string&>();
    const long long packet_layout_version = req_int(
        program, "packet_layout_version");
    if (backend == "cuda" && packet_layout_version != 2)
        reject("CUDA R1 programs require packet layout version 2");
    if (backend == "hip" && packet_layout_version != 1)
        reject("HIP R1 programs require packet layout version 1");
    const std::string& edge_strategy =
        normalized_schedule.at("edge_strategy").get_ref<const std::string&>();
    const long long logical = normalized_schedule.at(
        "edge_logical_subgroup_width").get<long long>();
    const long long native = normalized_target.at(
        "native_subgroup_width").get<long long>();
    if (edge_strategy == "wave"
        && (logical > native || native % logical != 0))
        reject("logical subgroup must divide the native subgroup");
    if (normalized_schedule.at("dynamic_shared_memory").get<long long>()
        != normalized_plan.at("dynamic_shared_memory").get<long long>())
        reject("schedule and launch-plan shared memory disagree");

    nlohmann::json identity = nlohmann::json::object();
    identity["schema_version"] = 1;
    identity["program"] = program;
    identity["target"] = normalized_target;
    identity["schedule"] = normalized_schedule;
    identity["launch_plan"] = normalized_plan;
    return canonical_json(identity);
}

nlohmann::json hip_target_metadata(const nlohmann::json& target)
{
    std::string raw;
    bool have_mapped_features = false;
    nlohmann::json mapped_features;
    long long subgroup = 64;
    if (target.is_string()) {
        raw = target.get<std::string>();
    } else if (target.is_object()) {
        // target.get(key, default) semantics: a present key wins over the
        // default even when its value is null, so a present-but-null
        // raw_agent_target must reject instead of falling back to the
        // architecture (Python: not isinstance(raw, str)).
        const auto raw_field = target.find("raw_agent_target");
        if (raw_field != target.end()) {
            if (!raw_field->is_string())
                reject("HIP target must look like 'gfxNNN[:feature...]'");
            raw = raw_field->get<std::string>();
        } else {
            const auto architecture = target.find("architecture");
            if (architecture != target.end() && architecture->is_string())
                raw = architecture->get<std::string>();
            else
                reject("HIP target must look like 'gfxNNN[:feature...]'");
        }
        // target_features has no fallback default, so a present null is
        // indistinguishable from an absent key (both mean "use the agent").
        const auto features_field = target.find("target_features");
        if (features_field != target.end() && !features_field->is_null()) {
            have_mapped_features = true;
            mapped_features = *features_field;
        }
        // Likewise a present-but-null native_subgroup_width is not an integer
        // and must reject rather than silently falling back to 64.
        const auto subgroup_field = target.find("native_subgroup_width");
        if (subgroup_field != target.end()) {
            if (!subgroup_field->is_number_integer())
                reject(
                    "HIP native subgroup width must be a positive integer");
            subgroup = subgroup_field->get<long long>();
        }
    } else {
        reject("HIP target must look like 'gfxNNN[:feature...]'");
    }
    std::string lowered = raw;
    std::transform(
        lowered.begin(), lowered.end(), lowered.begin(),
        [](unsigned char byte) {
            return static_cast<char>(std::tolower(byte));
        });
    if (!matches_hip_agent(lowered))
        reject("HIP target must look like 'gfxNNN[:feature...]'");
    const auto parts = split_string(lowered, ':');
    const std::string& architecture = parts.front();
    const std::vector<std::string> raw_features(
        parts.begin() + 1, parts.end());
    std::vector<std::string> features;
    if (!have_mapped_features) {
        features = raw_features;
    } else if (mapped_features.is_string()) {
        for (const auto& item :
             split_string(mapped_features.get<std::string>(), ':'))
            if (!item.empty())
                features.push_back(item);
    } else if (mapped_features.is_array()) {
        for (const auto& item : mapped_features)
            features.push_back(item.get<std::string>());
    } else {
        reject("HIP target_features must be a string or sequence");
    }
    for (const auto& item : features)
        if (!matches_feature(item))
            reject("HIP target feature must use a name followed by + or -");
    std::sort(features.begin(), features.end());
    features.erase(
        std::unique(features.begin(), features.end()), features.end());
    if (!raw_features.empty()) {
        auto sorted_raw = raw_features;
        std::sort(sorted_raw.begin(), sorted_raw.end());
        if (sorted_raw != features)
            reject("HIP raw agent and target features disagree");
    }
    if (subgroup <= 0)
        reject("HIP native subgroup width must be a positive integer");
    std::string joined;
    for (std::size_t index = 0; index < features.size(); ++index) {
        if (index)
            joined.push_back(':');
        joined += features[index];
    }
    nlohmann::json metadata = nlohmann::json::object();
    metadata["raw_agent_target"] = lowered;
    metadata["target_architecture"] = architecture;
    metadata["target_features"] = joined;
    metadata["native_subgroup_width"] = subgroup;
    return metadata;
}

nlohmann::json contract_groups(const nlohmann::json& contract)
{
    const long long channels = req_int(contract, "channels");
    for (const auto& path : contract.at("paths")) {
        if (path.at("connection_mode").get<std::string>() != "uvu"
            || path.at("path_shape")
                != nlohmann::json({channels, 1}))
            reject(
                "Execution R1 specialization requires uvu paths with shape "
                "[channels, 1]");
    }
    nlohmann::json groups = nlohmann::json::array();
    for (const auto& group : contract.at("groups"))
        groups.push_back(
            {group.at("l").get<long long>(),
             group.at("components").get<long long>(),
             static_cast<long long>(group.at("path_indices").size())});
    return groups;
}

nlohmann::json fixed_weight_path_rows(const nlohmann::json& contract)
{
    std::vector<long long> path_offsets{0};
    for (const auto& path : contract.at("paths"))
        path_offsets.push_back(
            path_offsets.back()
            + (2 * path.at("edge_l").get<long long>() + 1)
                * (2 * path.at("source_l").get<long long>() + 1));

    const auto find_path = [&path_offsets](long long row) -> long long {
        for (std::size_t index = 0; index + 1 < path_offsets.size(); ++index)
            if (path_offsets[index] <= row && row < path_offsets[index + 1])
                return static_cast<long long>(index);
        return -1;
    };

    std::map<long long, nlohmann::json> terms_by_row;
    for (const auto& term : contract.at("sparse_coupling").at("terms")) {
        const long long row = term.at("row").get<long long>();
        const long long path_index = find_path(row);
        if (path_index < 0)
            reject(
                "sparse coupling row " + std::to_string(row)
                + " is outside the fixed-weight path layout");
        auto entry = terms_by_row.find(row);
        if (entry == terms_by_row.end()) {
            nlohmann::json fresh = nlohmann::json::object();
            fresh["row"] = row;
            fresh["path"] = path_index;
            fresh["lm1"] = term.at("lm1");
            fresh["lm2"] = term.at("lm2");
            fresh["terms"] = nlohmann::json::array();
            fresh["terms"].push_back(term);
            terms_by_row.emplace(row, std::move(fresh));
            continue;
        }
        if (entry->second.at("path").get<long long>() != path_index
            || entry->second.at("lm1") != term.at("lm1")
            || entry->second.at("lm2") != term.at("lm2"))
            reject(
                "sparse coupling row " + std::to_string(row)
                + " does not have one angular layout");
        entry->second.at("terms").push_back(term);
    }

    nlohmann::json rows = nlohmann::json::array();
    for (std::size_t path_index = 0; path_index + 1 < path_offsets.size();
         ++path_index) {
        nlohmann::json path_rows = nlohmann::json::array();
        for (const auto& [row, entry] : terms_by_row) {
            if (path_offsets[path_index] <= row
                && row < path_offsets[path_index + 1])
                path_rows.push_back(entry);
        }
        rows.push_back(std::move(path_rows));
    }
    return rows;
}

nlohmann::json m0_terms(const nlohmann::json& contract)
{
    nlohmann::json terms = nlohmann::json::array();
    for (const auto& group : contract.at("monomial_groups"))
        for (const auto& term : group.at("terms")) {
            nlohmann::json exponents = nlohmann::json::array();
            for (const auto& value : term)
                exponents.push_back(value.get<long long>());
            terms.push_back(
                {group.at("output_component").get<long long>(),
                 std::move(exponents)});
        }
    return terms;
}

std::string rtc_include_text(const std::string& header_text)
{
    std::string text = header_text;
    replace_first(text, "#pragma once\n\n", "");
    replace_first(text, "#include <stdint.h>", std::string(rtc_type_shim));
    drop_export_declarations(text);
    const auto first = text.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos)
        return "";
    const auto last = text.find_last_not_of(" \t\n\r\f\v");
    return text.substr(first, last - first + 1);
}

std::string convert_precision_v2_source(
    const std::string& source, const std::string& backend,
    const std::string& precision)
{
    const nlohmann::json spec = precision_spec(precision);
    const std::string marker = "#include <cmath>";
    const auto split = source.find(marker);
    if (split == std::string::npos)
        reject("precision V2 source split marker missing");
    std::string header = source.substr(0, split);
    std::string body = marker + source.substr(split + marker.size());
    const bool host = backend == "host";
    const std::string prefix = host ? "Host" : "Cuda";
    const std::string macro_prefix = host ? "HOST" : "CUDA";
    replace_all(
        body, "SymmetrixJit" + prefix + "RadialSplineV1",
        "SymmetrixJit" + prefix + "RadialSplineV2");
    const std::string packets[4] = {
        "ForwardArgs", "SourceArgs", "EdgeArgs", "Plugin"};
    for (const auto& packet : packets) {
        const std::string from = packet == "Plugin"
            ? "SymmetrixJit" + prefix + "PluginV1"
            : "SymmetrixJit" + prefix + "R1" + packet + "V1";
        const std::string to = packet == "Plugin"
            ? "SymmetrixJit" + prefix + "PluginV2"
            : "SymmetrixJit" + prefix + "R1" + packet + "V2";
        replace_all(body, from, to);
    }
    replace_all(
        body, "_" + macro_prefix + "_R1_FORWARD_OWNER_V1",
        "_" + macro_prefix + "_R1_FORWARD_OWNER_V2");
    replace_all(
        body, "_" + macro_prefix + "_R1_SOURCE_OWNER_V1",
        "_" + macro_prefix + "_R1_SOURCE_OWNER_V2");
    replace_all(
        body, "_" + macro_prefix + "_R1_COMPENSATED_SOURCE_OWNER_V1",
        "_" + macro_prefix + "_R1_COMPENSATED_SOURCE_OWNER_V2");
    replace_all(
        body, "_" + macro_prefix + "_R1_EDGE_OWNER_V1",
        "_" + macro_prefix + "_R1_EDGE_OWNER_V2");
    replace_all(
        body, "_" + macro_prefix + "_R1_FORWARD_LAUNCH_V1",
        "_" + macro_prefix + "_R1_FORWARD_LAUNCH_V2");
    replace_all(
        body, "_" + macro_prefix + "_R1_COORDINATE_REVERSE_LAUNCH_V1",
        "_" + macro_prefix + "_R1_COORDINATE_REVERSE_LAUNCH_V2");
    replace_all(
        body, "SYMMETRIX_JIT_" + macro_prefix + "_PLUGIN_ABI_VERSION,",
        "SYMMETRIX_JIT_" + macro_prefix + "_PLUGIN_ABI_VERSION_V2,");
    replace_all(
        body, "symmetrix_jit_" + backend + "_plugin_query_v1",
        "symmetrix_jit_" + backend + "_plugin_query_v2");

    const std::pair<std::string, std::string> pointer_fields[7] = {
        {"radial.coefficients[", "static_cast<const Scalar*>(radial.coefficients)["},
        {"args->output_adjoint[", "static_cast<const Scalar*>(args->output_adjoint)["},
        {"args->harmonics_values[", "static_cast<const Scalar*>(args->harmonics_values)["},
        {"args->neighbor_features[", "static_cast<const Scalar*>(args->neighbor_features)["},
        {"args->harmonics_gradients[", "static_cast<const Scalar*>(args->harmonics_gradients)["},
        {"args->output[", "static_cast<Scalar*>(args->output)["},
        {"args->source_adjoint[", "static_cast<Scalar*>(args->source_adjoint)["},
    };
    for (const auto& [from, to] : pointer_fields)
        replace_all(body, from, to);
    word_replace(body, "Scalar");
    replace_first(
        body, "namespace {\n",
        "namespace {\n\nusing Scalar = "
            + spec.at("cpp").get<std::string>() + ";\n");

    std::string capability_tail;
    std::string scalar_macro;
    if (host) {
        const std::string untiled =
            "        | SYMMETRIX_JIT_HOST_R1_EDGE_OWNER_V2,\n";
        capability_tail =
            "        | SYMMETRIX_JIT_HOST_R1_EDGE_OWNER_V2\n"
            "        | SYMMETRIX_JIT_HOST_R1_SOURCE_CHANNEL_TILE_32_V2\n"
            "        | SYMMETRIX_JIT_HOST_R1_FORWARD_CHANNEL_TILE_16_V2,\n";
        replace_first(body, untiled, capability_tail);
        scalar_macro = spec.at("host_scalar_macro").get<std::string>();
    } else {
        capability_tail =
            "        | SYMMETRIX_JIT_CUDA_R1_COORDINATE_REVERSE_LAUNCH_V2,\n";
        scalar_macro = spec.at("cuda_scalar_macro").get<std::string>();
    }
    replace_first(
        body, capability_tail + "    0u,\n",
        capability_tail + "    " + scalar_macro + ",\n    sizeof(Scalar),\n"
            + "    0u,\n");
    return header + body;
}

std::string convert_gpu_module_precision(
    const std::string& source, const std::string& precision)
{
    if (precision == "float32")
        return source;
    if (precision != "float64")
        reject("MH1 GPU module precision must be 'float32' or 'float64'");
    std::string converted = source;
    replace_all(converted, "static_cast<float>", "static_cast<double>");
    replace_all(converted, "const float*", "const double*");
    replace_all(converted, "float*", "double*");
    replace_all(converted, "float&", "double&");
    replace_all(converted, "float ", "double ");
    replace_all(converted, "sizeof(float)", "sizeof(double)");
    replace_all(converted, "expf(", "exp(");
    replace_all(converted, "sqrtf(", "sqrt(");
    replace_all(converted, "fmaf(", "fma(");
    // energy_scale is passed by value in the stable v4 packet. Keeping that
    // field float preserves packet layout; generated arithmetic promotes it.
    replace_all(converted, "double energy_scale;", "float energy_scale;");
    return converted;
}

std::string convert_host_spline_precision(
    const std::string& source, const std::string& precision)
{
    if (precision == "float32")
        return source;
    if (precision != "float64")
        reject("MH1 host spline precision must be 'float32' or 'float64'");
    std::string converted = source;
    replace_all(converted, "static_cast<float>", "static_cast<double>");
    replace_all(converted, "const float", "const double");
    replace_all(converted, "float*", "double*");
    replace_all(converted, "float&", "double&");
    replace_all(converted, "float ", "double ");
    replace_all(converted, "sizeof(float)", "sizeof(double)");
    return converted;
}

} // namespace symmetrix::codegen
