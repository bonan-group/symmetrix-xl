#include "jit_stage_source_identity.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace symmetrix::stageidentity {

namespace {

using codegen::JitManifestError;

bool is_digest(std::string_view value)
{
    if (value.size() != 64)
        return false;
    return std::all_of(value.begin(), value.end(), [](unsigned char byte) {
        return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'f');
    });
}

bool is_identifier(std::string_view value)
{
    if (value.empty())
        return false;
    const auto first = static_cast<unsigned char>(value.front());
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z')
          || first == '_'))
        return false;
    return std::all_of(value.begin() + 1, value.end(), [](unsigned char byte) {
        return (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z')
            || (byte >= '0' && byte <= '9') || byte == '_';
    });
}

bool is_cpp_keyword(std::string_view value)
{
    static constexpr std::string_view keywords[] = {
        "alignas", "alignof", "and", "and_eq", "asm", "atomic_cancel",
        "atomic_commit", "atomic_noexcept", "auto", "bitand", "bitor", "bool",
        "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
        "class", "compl", "concept", "const", "consteval", "constexpr",
        "constinit", "const_cast", "continue", "co_await", "co_return",
        "co_yield", "decltype", "default", "delete", "do", "double",
        "dynamic_cast", "else", "enum", "explicit", "export", "extern",
        "false", "float", "for", "friend", "goto", "if", "inline", "int",
        "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected",
        "public", "reflexpr", "register", "reinterpret_cast", "requires",
        "return", "short", "signed", "sizeof", "static", "static_assert",
        "static_cast", "struct", "switch", "synchronized", "template",
        "this", "thread_local", "throw", "true", "try", "typedef", "typeid",
        "typename", "union", "unsigned", "using", "virtual", "void",
        "volatile", "wchar_t", "while", "xor", "xor_eq"};
    return std::find(std::begin(keywords), std::end(keywords), value)
        != std::end(keywords);
}

bool is_reserved_identifier(std::string_view value)
{
    if (value.find("__") != std::string_view::npos)
        return true;
    if (value.size() >= 2 && value.front() == '_')
        return static_cast<unsigned char>(value[1]) >= 'A'
            && static_cast<unsigned char>(value[1]) <= 'Z';
    return false;
}

bool plain_file_name(std::string_view value)
{
    if (value.empty() || value == "." || value == "..")
        return false;
    return value.find('/') == std::string_view::npos
        && value.find('\\') == std::string_view::npos
        && value.find('\0') == std::string_view::npos;
}

// Non-owning line iteration: no vector of line indices and no line copies.
struct LineCursor {
    std::string_view text;
    std::size_t position = 0;

    std::optional<std::string_view> next()
    {
        if (position >= text.size())
            return std::nullopt;
        const std::size_t newline = text.find('\n', position);
        const std::size_t end =
            newline == std::string_view::npos ? text.size() : newline;
        const std::string_view line = text.substr(position, end - position);
        position = newline == std::string_view::npos ? text.size() : newline + 1;
        return line;
    }
};

bool contains(std::string_view text, std::string_view token)
{
    return text.find(token) != std::string_view::npos;
}

void require_marker_own_line(
    std::string_view line, std::string_view marker, const char* label)
{
    if (contains(line, marker) && line != marker)
        throw std::invalid_argument(
            std::string(label) + " marker must occupy its own line");
}

const nlohmann::json* member(const nlohmann::json& object, const char* key)
{
    if (!object.is_object())
        return nullptr;
    const auto found = object.find(key);
    return found == object.end() ? nullptr : &*found;
}

const std::string& require_string(
    const nlohmann::json& object, const char* key, const char* label)
{
    const auto* value = member(object, key);
    if (value == nullptr || !value->is_string())
        throw JitManifestError(
            std::string("source manifest ") + label + " must be a string");
    return value->get_ref<const std::string&>();
}

std::uint64_t require_size(
    const nlohmann::json& object, const char* key, const char* label,
    bool positive)
{
    const auto* value = member(object, key);
    if (value != nullptr && value->is_number_unsigned()) {
        const std::uint64_t number = value->get<std::uint64_t>();
        if (positive && number == 0)
            throw JitManifestError(
                std::string("source manifest ") + label
                + " must be a positive integer");
        return number;
    }
    if (value != nullptr && value->is_number_integer()) {
        const long long number = value->get<long long>();
        if (number < 0 || (positive && number == 0))
            throw JitManifestError(
                std::string("source manifest ") + label
                + (positive ? " must be a positive integer"
                            : " must be a nonnegative integer"));
        return static_cast<std::uint64_t>(number);
    }
    throw JitManifestError(
        std::string("source manifest ") + label
        + (positive ? " must be a positive integer"
                    : " must be a nonnegative integer"));
}

void require_exact_fields(
    const nlohmann::json& object, const std::set<std::string>& expected,
    const char* label,
    const std::set<std::string>& optional = std::set<std::string>())
{
    if (!object.is_object())
        throw JitManifestError(
            std::string("source manifest ") + label + " must be an object");
    std::set<std::string> actual;
    for (auto iterator = object.begin(); iterator != object.end(); ++iterator)
        actual.insert(iterator.key());
    bool allowed = true;
    for (const auto& key : actual)
        if (expected.find(key) == expected.end()
            && optional.find(key) == optional.end())
            allowed = false;
    for (const auto& key : expected)
        if (actual.find(key) == actual.end())
            allowed = false;
    if (!allowed)
        throw JitManifestError(
            std::string("source manifest ") + label
            + " has an unexpected field set");
}

void require_string_list(const nlohmann::json& value, const char* label)
{
    if (!value.is_array())
        throw JitManifestError(
            std::string("source manifest ") + label + " must be an array");
    for (const auto& item : value)
        if (!item.is_string())
            throw JitManifestError(
                std::string("source manifest ") + label
                + " entries must be strings");
}

// One installed entry is exactly the manifest plus the one artifact it names.
// A source payload, an editor backup, or any other file would make the layout
// ambiguous and is refused rather than ignored.
void require_installed_entry_layout(
    const std::filesystem::path& directory, const nlohmann::json& manifest)
{
    const std::string artifact_name =
        manifest.at("artifact").at("name").get<std::string>();
    const std::string source_name =
        manifest.at("source_name").get<std::string>();
    if (source_name == artifact_name)
        throw JitManifestError(
            "installed stage source name collides with its artifact");
    std::error_code error;
    for (std::filesystem::directory_iterator iterator(directory, error), end;
         !error && iterator != end; iterator.increment(error)) {
        const std::string name = iterator->path().filename().string();
        if (name == std::string(source_manifest_filename)
            || name == artifact_name)
            continue;
        if (name == source_name)
            throw JitManifestError(
                "installed stage entry must not carry generated source '"
                + name + "'");
        throw JitManifestError(
            "installed stage entry has unexpected file '" + name + "'");
    }
    if (error)
        throw JitManifestError(
            "could not inspect the installed stage entry: " + directory.string()
            + ": " + error.message());
}

// Generic module structure only: the installed artifact is an ELF module whose
// class, byte order, and machine agree with the recorded target. Machine code
// shape beyond this envelope is the loader's per-kind admission; the package
// audit must not duplicate an identity engine.
void require_manifest_target(
    const nlohmann::json& manifest, const std::string& expected_target)
{
    if (expected_target.empty())
        return;
    const auto& provenance = manifest.at("provenance");
    const auto found = provenance.find("target");
    const std::string actual = found != provenance.end() && found->is_string()
        ? found->get<std::string>() : std::string("<missing>");
    if (actual != expected_target)
        throw JitManifestError(
            "stage manifest target '" + actual
            + "' does not match requested target '" + expected_target + "'");
}

void require_installed_artifact_structure(
    const std::filesystem::path& path, const nlohmann::json& manifest,
    const std::string& bytes)
{
    const auto read_u16 = [&bytes](std::size_t offset) -> std::uint16_t {
        const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
        if (bytes[5] == 2)
            return static_cast<std::uint16_t>(
                (static_cast<std::uint16_t>(raw[offset]) << 8)
                | raw[offset + 1]);
        return static_cast<std::uint16_t>(
            raw[offset] | (static_cast<std::uint16_t>(raw[offset + 1]) << 8));
    };
    if (bytes.size() < 64 || bytes.compare(0, 4, "\x7f""ELF") != 0)
        throw JitManifestError(
            "installed stage artifact is not an ELF module: " + path.string());
    if ((bytes[4] != 1 && bytes[4] != 2) || (bytes[5] != 1 && bytes[5] != 2)
        || bytes[6] != 1)
        throw JitManifestError(
            "installed stage artifact has an unsupported ELF envelope: "
            + path.string());
    const auto type = read_u16(16);
    const auto machine = read_u16(18);
    const auto& provenance = manifest.at("provenance");
    const auto target = provenance.contains("target")
        && provenance.at("target").is_string()
        ? provenance.at("target").get<std::string>() : std::string();
    if (target == std::string(target_host)) {
        if (type != 3)
            throw JitManifestError(
                "installed host stage artifact is not a shared object: "
                + path.string());
        if (machine == 190 || machine == 224)
            throw JitManifestError(
                "installed stage artifact machine does not match host target: "
                + path.string());
    } else if (is_device_target(target)) {
        // NVRTC emits an executable cubin container (ET_EXEC, type 2); some
        // toolchains emit relocatable (ET_REL) or shared (ET_DYN) objects.
        if (type != 1 && type != 2 && type != 3)
            throw JitManifestError(
                "installed device stage artifact is not a module: "
                + path.string());
        const auto expected_machine = is_gfx_target(target) ? 224 : 190;
        if (machine != expected_machine)
            throw JitManifestError(
                "installed stage artifact machine does not match " + target
                + " target: " + path.string());
    } else if (!target.empty()) {
        throw JitManifestError(
            "installed stage artifact records an unsupported target '" + target
            + "'");
    }
}

std::string read_regular_file(
    const std::filesystem::path& path, const char* label)
{
    std::error_code error;
    if (std::filesystem::is_symlink(path, error))
        throw JitManifestError(
            std::string("JIT cached ") + label + " must not be a symlink: "
            + path.string());
    error.clear();
    if (!std::filesystem::is_regular_file(path, error) || error)
        throw JitManifestError(
            std::string("JIT cached ") + label + " is missing or not a regular "
            "file: " + path.string());
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw JitManifestError(
            std::string("JIT cached ") + label + " is missing: "
            + path.string());
    return std::string(
        (std::istreambuf_iterator<char>(stream)),
        std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------
// Metadata block grammar
// ---------------------------------------------------------------------------

std::string_view target_linkage(std::string_view target)
{
    return is_device_target(target)
        ? std::string_view("extern \"C\" __device__ __constant__ ")
        : std::string_view("extern \"C\" ");
}

void validate_metadata(const nlohmann::json& metadata)
{
    if (!metadata.is_object())
        throw std::invalid_argument(
            "stage metadata must be a JSON object of scalar values");
    for (auto iterator = metadata.begin(); iterator != metadata.end();
         ++iterator) {
        const std::string& key = iterator.key();
        if (!is_identifier(key))
            throw std::invalid_argument(
                "stage metadata key '" + key + "' is not a C identifier");
        if (is_cpp_keyword(key))
            throw std::invalid_argument(
                "stage metadata key '" + key + "' is a C++ keyword");
        if (is_reserved_identifier(key))
            throw std::invalid_argument(
                "stage metadata key '" + key + "' is a reserved identifier");
        const nlohmann::json& value = iterator.value();
        if (value.is_string()) {
            continue;
        } else if (value.is_boolean() || value.is_number_unsigned()
                   || value.is_number_integer()) {
            continue;
        } else if (value.is_number_float()) {
            if (!std::isfinite(value.get<double>()))
                throw std::invalid_argument(
                    "stage metadata value for '" + key + "' must be finite");
            continue;
        }
        throw std::invalid_argument(
            "stage metadata value for '" + key
            + "' must be a string, number, or boolean");
    }
    const std::string canonical = codegen::canonical_json(metadata);
    if (contains(canonical, metadata_begin)
        || contains(canonical, metadata_end))
        throw std::invalid_argument(
            "stage metadata values must not contain a metadata marker");
}

std::string aggregate_line(
    const nlohmann::json& metadata, std::string_view target)
{
    return std::string(target_linkage(target)) + "char "
        + std::string(metadata_symbol) + "[] = "
        + codegen::c_string(codegen::canonical_json(metadata)) + ";";
}

std::string field_line(
    const std::string& key, const nlohmann::json& value,
    std::string_view target)
{
    const std::string symbol = std::string(metadata_symbol) + "_" + key;
    const std::string linkage(target_linkage(target));
    if (value.is_string())
        return linkage + "char " + symbol + "[] = "
            + codegen::c_string(value.get_ref<const std::string&>()) + ";";
    if (value.is_boolean())
        return linkage + "int " + symbol + " = "
            + (value.get<bool>() ? "1" : "0") + ";";
    if (value.is_number_unsigned())
        return linkage + "unsigned long long " + symbol + " = "
            + std::to_string(value.get<unsigned long long>()) + "u;";
    if (value.is_number_integer())
        return linkage + "long long " + symbol + " = "
            + std::to_string(value.get<long long>()) + ";";
    return linkage + "double " + symbol + " = "
        + codegen::python_float_repr(value.get<double>()) + ";";
}

struct ParsedAggregate {
    nlohmann::json metadata;
    std::string_view target;
};

ParsedAggregate parse_aggregate_line(std::string_view line)
{
    const std::string host_prefix =
        std::string("extern \"C\" char ") + std::string(metadata_symbol)
        + "[] = ";
    const std::string device_prefix =
        std::string("extern \"C\" __device__ __constant__ char ")
        + std::string(metadata_symbol) + "[] = ";
    std::string_view target;
    std::string_view literal;
    if (line.starts_with(host_prefix)) {
        target = target_host;
        literal = line.substr(host_prefix.size());
    } else if (line.starts_with(device_prefix)) {
        target = target_device;
        literal = line.substr(device_prefix.size());
    } else {
        throw std::invalid_argument(
            "generated stage metadata block must start with the aggregate "
            "query-only constant");
    }
    if (literal.size() < 2 || literal.back() != ';')
        throw std::invalid_argument(
            "generated stage metadata aggregate declaration is malformed");
    literal.remove_suffix(1);
    nlohmann::json outer;
    try {
        outer = nlohmann::json::parse(std::string(literal));
    } catch (const nlohmann::json::exception&) {
        throw std::invalid_argument(
            "generated stage metadata aggregate is not a C string literal");
    }
    if (!outer.is_string())
        throw std::invalid_argument(
            "generated stage metadata aggregate is not a string literal");
    const std::string canonical = outer.get<std::string>();
    nlohmann::json metadata;
    try {
        metadata = nlohmann::json::parse(canonical);
    } catch (const nlohmann::json::exception&) {
        throw std::invalid_argument(
            "generated stage metadata aggregate is not canonical JSON");
    }
    if (codegen::canonical_json(metadata) != canonical)
        throw std::invalid_argument(
            "generated stage metadata aggregate is not canonical JSON");
    validate_metadata(metadata);
    return {std::move(metadata), target};
}

bool same_line(std::string_view actual, const std::string& expected)
{
    return actual == expected;
}

void validate_metadata_block(std::string_view block)
{
    LineCursor cursor{block};
    const auto begin = cursor.next();
    if (!begin.has_value() || *begin != metadata_begin)
        throw std::invalid_argument(
            "generated stage metadata block does not start with its begin "
            "marker");
    const auto aggregate = cursor.next();
    if (!aggregate.has_value())
        throw std::invalid_argument(
            "generated stage metadata block is empty");
    const ParsedAggregate parsed = parse_aggregate_line(*aggregate);
    if (!same_line(
            *aggregate, aggregate_line(parsed.metadata, parsed.target)))
        throw std::invalid_argument(
            "generated stage metadata aggregate declaration is not canonical");
    for (auto iterator = parsed.metadata.begin();
         iterator != parsed.metadata.end(); ++iterator) {
        const auto line = cursor.next();
        const std::string expected =
            field_line(iterator.key(), iterator.value(), parsed.target);
        if (!line.has_value() || !same_line(*line, expected))
            throw std::invalid_argument(
                "generated stage metadata block contains a declaration that "
                "is not the canonical query-only constant for '"
                + iterator.key() + "'");
    }
    const auto end = cursor.next();
    if (!end.has_value() || *end != metadata_end)
        throw std::invalid_argument(
            "generated stage metadata block carries unexpected declarations "
            "or a missing end marker");
    if (cursor.next().has_value())
        throw std::invalid_argument(
            "generated stage metadata block carries content after its end "
            "marker");
}

} // namespace

std::string semantic_source(const std::string& full_source)
{
    LineCursor cursor{full_source};
    std::size_t line_start = 0;
    std::optional<std::size_t> block_begin;
    std::optional<std::size_t> block_end;
    while (const auto line = cursor.next()) {
        require_marker_own_line(*line, metadata_begin, "metadata begin");
        require_marker_own_line(*line, metadata_end, "metadata end");
        if (*line == metadata_begin) {
            if (block_begin.has_value())
                throw std::invalid_argument(
                    "generated stage source carries nested or multiple "
                    "metadata blocks");
            block_begin = line_start;
        } else if (*line == metadata_end) {
            if (!block_begin.has_value())
                throw std::invalid_argument(
                    "generated stage source carries a metadata end marker "
                    "without a begin marker");
            if (block_end.has_value())
                throw std::invalid_argument(
                    "generated stage source carries multiple metadata blocks");
            block_end = cursor.position;
        }
        line_start = cursor.position;
    }
    if (!block_begin.has_value())
        return full_source;
    if (!block_end.has_value())
        throw std::invalid_argument(
            "generated stage source carries an unterminated metadata block");
    if (*block_end != full_source.size())
        throw std::invalid_argument(
            "generated stage source metadata block is not the final content");
    validate_metadata_block(
        std::string_view(full_source).substr(
            *block_begin, *block_end - *block_begin));
    // The canonical generator prefixes the block with one newline; that
    // terminator belongs to the block, not to the semantic source.
    std::size_t semantic_end = *block_begin;
    if (semantic_end > 0 && full_source[semantic_end - 1] == '\n')
        --semantic_end;
    std::string semantic;
    semantic.reserve(semantic_end + (full_source.size() - *block_end));
    semantic.append(full_source, 0, semantic_end);
    semantic.append(full_source, *block_end, std::string::npos);
    return semantic;
}

SourceIdentity source_identity(const std::string& full_source)
{
    const std::string semantic = semantic_source(full_source);
    SourceIdentity identity;
    identity.stage_key = codegen::sha256_hex(semantic);
    identity.semantic_size = static_cast<std::uint64_t>(semantic.size());
    identity.full_sha256 = codegen::sha256_hex(full_source);
    return identity;
}

std::string append_stage_metadata(
    const std::string& source, const nlohmann::json& metadata,
    const std::string& target)
{
    if (!is_supported_target(target))
        throw std::invalid_argument(
            "unsupported stage metadata target '" + target + "'");
    if (contains(source, metadata_begin) || contains(source, metadata_end))
        throw std::invalid_argument(
            "semantic stage source already carries a metadata marker");
    validate_metadata(metadata);

    // The block owns the line terminator that introduces it: removal restores
    // the semantic bytes exactly whether or not the source already ended with
    // a newline.
    std::string block;
    block += "\n";
    block += metadata_begin;
    block += "\n";
    block += aggregate_line(metadata, target);
    block += "\n";
    for (auto iterator = metadata.begin(); iterator != metadata.end();
         ++iterator) {
        block += field_line(iterator.key(), iterator.value(), target);
        block += "\n";
    }
    block += metadata_end;
    block += "\n";
    return source + block;
}

nlohmann::json build_source_manifest(
    const SourceIdentity& identity, const std::string& source_name,
    const std::string& artifact_name, const std::string& artifact_sha256,
    std::uint64_t artifact_size,
    const std::vector<std::string>& compiler_command,
    const std::vector<std::string>& compiler_options,
    const nlohmann::json& provenance,
    const std::string& access_sha256)
{
    if (source_name.empty())
        throw std::invalid_argument("source manifest source name is empty");
    if (artifact_name.empty())
        throw std::invalid_argument("source manifest artifact name is empty");
    if (artifact_size == 0)
        throw std::invalid_argument(
            "source manifest artifact size must be positive");
    if (!is_digest(identity.stage_key) || !is_digest(identity.full_sha256))
        throw std::invalid_argument(
            "source manifest identity digests must be lowercase SHA-256");
    if (!is_digest(artifact_sha256))
        throw std::invalid_argument(
            "source manifest artifact digest must be lowercase SHA-256");
    if (!provenance.is_object())
        throw std::invalid_argument(
            "source manifest provenance must be an object");
    if (!access_sha256.empty() && !is_digest(access_sha256))
        throw std::invalid_argument(
            "source manifest access digest must be lowercase SHA-256");
    nlohmann::json manifest{
        {"format", std::string(source_manifest_format)},
        {"source_name", source_name},
        {"source_identity",
         {{"stage_key", identity.stage_key},
          {"semantic_size", identity.semantic_size},
          {"full_sha256", identity.full_sha256}}},
        {"artifact",
         {{"name", artifact_name},
          {"sha256", artifact_sha256},
          {"size", artifact_size}}},
        {"compiler_command", compiler_command},
        {"compiler_options", compiler_options},
        {"provenance", provenance},
    };
    if (!access_sha256.empty())
        manifest["access_sha256"] = access_sha256;
    return manifest;
}

void validate_source_manifest(const nlohmann::json& manifest)
{
    require_exact_fields(
        manifest,
        {"format", "source_name", "source_identity", "artifact",
         "compiler_command", "compiler_options", "provenance"},
        "record", {"access_sha256"});
    if (require_string(manifest, "format", "format") != source_manifest_format)
        throw JitManifestError(
            "source manifest is not a symmetrix-stage-source-manifest/1 file");
    if (manifest.contains("access_sha256")) {
        if (!manifest.at("access_sha256").is_string()
            || !is_digest(
                manifest.at("access_sha256").get_ref<const std::string&>()))
            throw JitManifestError(
                "source manifest access digest must be lowercase SHA-256");
    }
    if (require_string(manifest, "source_name", "source name").empty())
        throw JitManifestError("source manifest source name is empty");

    const nlohmann::json& identity = *member(manifest, "source_identity");
    require_exact_fields(
        identity, {"stage_key", "semantic_size", "full_sha256"},
        "source identity");
    if (!is_digest(require_string(identity, "stage_key", "stage key"))
        || !is_digest(require_string(identity, "full_sha256", "full digest")))
        throw JitManifestError(
            "source manifest identity digests must be lowercase SHA-256");
    require_size(identity, "semantic_size", "semantic size", false);

    const nlohmann::json& artifact = *member(manifest, "artifact");
    require_exact_fields(artifact, {"name", "sha256", "size"}, "artifact");
    if (require_string(artifact, "name", "artifact name").empty())
        throw JitManifestError("source manifest artifact name is empty");
    if (!is_digest(require_string(artifact, "sha256", "artifact digest")))
        throw JitManifestError(
            "source manifest artifact digest must be lowercase SHA-256");
    require_size(artifact, "size", "artifact size", true);

    require_string_list(
        *member(manifest, "compiler_command"), "compiler command");
    require_string_list(
        *member(manifest, "compiler_options"), "compiler options");
    if (!member(manifest, "provenance")->is_object())
        throw JitManifestError(
            "source manifest provenance must be an object");
}

LocalEntry validate_local_entry_contents(
    const std::filesystem::path& directory,
    const std::string& expected_stage_key,
    const std::string& expected_target)
{
    LocalEntry local;
    local.entry_path = directory;
    local.manifest_path =
        directory / std::string(source_manifest_filename);
    // Validate every path component before opening any content.
    std::error_code error;
    if (std::filesystem::is_symlink(directory, error))
        throw JitManifestError(
            "JIT cached source entry must not be a symlink: "
            + directory.string());
    if (std::filesystem::is_symlink(local.manifest_path, error))
        throw JitManifestError(
            "JIT cached source manifest must not be a symlink");
    error.clear();
    if (!std::filesystem::is_regular_file(local.manifest_path, error)
        || error)
        throw JitManifestError(
            "JIT cached source manifest is missing: "
            + local.manifest_path.string());
    const std::string manifest_text =
        read_regular_file(local.manifest_path, "source manifest");
    try {
        local.manifest = nlohmann::json::parse(manifest_text);
    } catch (const std::exception& error) {
        throw JitManifestError(
            "JIT cached source manifest is malformed: "
            + std::string(error.what()));
    }
    validate_source_manifest(local.manifest);
    require_manifest_target(local.manifest, expected_target);

    const nlohmann::json& identity = local.manifest.at("source_identity");
    const std::string stage_key = identity.at("stage_key").get<std::string>();
    if (!expected_stage_key.empty() && stage_key != expected_stage_key)
        throw JitManifestError(
            "JIT cached source stage key does not match the requested source");

    const std::string source_name =
        local.manifest.at("source_name").get<std::string>();
    if (!plain_file_name(source_name))
        throw JitManifestError(
            "JIT cached source name is not a plain file name");
    local.source_path = directory / source_name;
    const std::string artifact_name =
        local.manifest.at("artifact").at("name").get<std::string>();
    if (!plain_file_name(artifact_name))
        throw JitManifestError(
            "JIT cached artifact name is not a plain file name");
    local.artifact_path = directory / artifact_name;

    if (std::filesystem::is_symlink(local.source_path, error))
        throw JitManifestError(
            "JIT cached source must not be a symlink");
    error.clear();
    if (!std::filesystem::is_regular_file(local.source_path, error) || error)
        throw JitManifestError(
            "JIT cached source is missing or not a regular file");
    if (std::filesystem::is_symlink(local.artifact_path, error))
        throw JitManifestError(
            "JIT cached artifact must not be a symlink");
    error.clear();
    if (!std::filesystem::is_regular_file(local.artifact_path, error)
        || error)
        throw JitManifestError(
            "JIT cached artifact is missing or not a regular file");

    const std::string stored_source =
        read_regular_file(local.source_path, "source");
    SourceIdentity recomputed;
    try {
        recomputed = source_identity(stored_source);
    } catch (const std::invalid_argument& error) {
        throw JitManifestError(
            "JIT cached source is malformed: " + std::string(error.what()));
    }
    local.identity = recomputed;
    if (recomputed.stage_key != stage_key
        || recomputed.semantic_size
            != identity.at("semantic_size").get<std::uint64_t>()
        || recomputed.full_sha256
            != identity.at("full_sha256").get<std::string>())
        throw JitManifestError(
            "JIT cached source identity does not match the stored source");

    const nlohmann::json& artifact = local.manifest.at("artifact");
    const std::uint64_t size =
        static_cast<std::uint64_t>(std::filesystem::file_size(
            local.artifact_path, error));
    if (error)
        throw JitManifestError(
            "could not read the JIT cached artifact: "
            + local.artifact_path.string());
    if (size == 0
        || size != artifact.at("size").get<std::uint64_t>())
        throw JitManifestError(
            "JIT cached artifact size does not match the manifest");
    const std::string artifact_bytes =
        read_regular_file(local.artifact_path, "artifact");
    if (codegen::sha256_hex(artifact_bytes)
        != artifact.at("sha256").get<std::string>())
        throw JitManifestError(
            "JIT cached artifact digest does not match the manifest");
    return local;
}

LocalEntry validate_local_entry(
    const std::filesystem::path& entry_path,
    const std::string& expected_stage_key,
    const std::string& expected_target)
{
    const std::string name = entry_path.filename().string();
    if (!is_digest(name))
        throw JitManifestError(
            "JIT cached source entry is not hash-addressed");
    if (!expected_stage_key.empty() && name != expected_stage_key)
        throw JitManifestError(
            "JIT cached source entry is not stored under its stage key");
    return validate_local_entry_contents(entry_path, name, expected_target);
}

InstalledEntry validate_installed_entry(
    const std::filesystem::path& entry_path,
    const std::string& expected_stage_key,
    const std::string& expected_target)
{
    InstalledEntry entry;
    entry.entry_path = entry_path;
    const std::string name = entry_path.filename().string();
    if (!is_digest(name))
        throw JitManifestError(
            "installed stage entry is not hash-addressed");
    if (!expected_stage_key.empty() && name != expected_stage_key)
        throw JitManifestError(
            "installed stage entry is not stored under its stage key");
    std::error_code error;
    if (std::filesystem::is_symlink(entry_path, error))
        throw JitManifestError(
            "installed stage entry must not be a symlink: "
            + entry_path.string());
    entry.manifest_path = entry_path / std::string(source_manifest_filename);
    if (std::filesystem::is_symlink(entry.manifest_path, error))
        throw JitManifestError(
            "installed stage manifest must not be a symlink");
    error.clear();
    if (!std::filesystem::is_regular_file(entry.manifest_path, error) || error)
        throw JitManifestError(
            "installed stage manifest is missing: "
            + entry.manifest_path.string());
    const std::string manifest_text =
        read_regular_file(entry.manifest_path, "installed stage manifest");
    try {
        entry.manifest = nlohmann::json::parse(manifest_text);
    } catch (const std::exception& parse_error) {
        throw JitManifestError(
            "installed stage manifest is malformed: "
            + std::string(parse_error.what()));
    }
    validate_source_manifest(entry.manifest);
    require_manifest_target(entry.manifest, expected_target);
    require_installed_entry_layout(entry_path, entry.manifest);
    if (entry.manifest.contains("access_sha256")) {
        const auto& provenance = entry.manifest.at("provenance");
        const std::string& recorded =
            entry.manifest.at("access_sha256").get_ref<const std::string&>();
        if (provenance.contains("access_sha256")
            && (!provenance.at("access_sha256").is_string()
                || provenance.at("access_sha256").get<std::string>()
                    != recorded))
            throw JitManifestError(
                "installed stage access digest disagrees with its provenance");
        if (provenance.contains("access")
            && provenance.at("access").is_string()
            && codegen::sha256_hex(
                   provenance.at("access").get_ref<const std::string&>())
                != recorded)
            throw JitManifestError(
                "installed stage access digest disagrees with its recorded "
                "access declaration");
    }

    const nlohmann::json& identity = entry.manifest.at("source_identity");
    const std::string stage_key = identity.at("stage_key").get<std::string>();
    if (!expected_stage_key.empty() && stage_key != expected_stage_key)
        throw JitManifestError(
            "installed stage key does not match the requested source");
    entry.identity.stage_key = stage_key;
    entry.identity.semantic_size =
        identity.at("semantic_size").get<std::uint64_t>();
    entry.identity.full_sha256 =
        identity.at("full_sha256").get<std::string>();

    const std::string artifact_name =
        entry.manifest.at("artifact").at("name").get<std::string>();
    if (!plain_file_name(artifact_name))
        throw JitManifestError(
            "installed stage artifact name is not a plain file name");
    entry.artifact_path = entry_path / artifact_name;
    if (std::filesystem::is_symlink(entry.artifact_path, error))
        throw JitManifestError(
            "installed stage artifact must not be a symlink");
    error.clear();
    if (!std::filesystem::is_regular_file(entry.artifact_path, error) || error)
        throw JitManifestError(
            "installed stage artifact is missing or not a regular file");
    const nlohmann::json& artifact = entry.manifest.at("artifact");
    const std::uint64_t size = static_cast<std::uint64_t>(
        std::filesystem::file_size(entry.artifact_path, error));
    if (error)
        throw JitManifestError(
            "could not read the installed stage artifact: "
            + entry.artifact_path.string());
    if (size == 0 || size != artifact.at("size").get<std::uint64_t>())
        throw JitManifestError(
            "installed stage artifact size does not match the manifest");
    const std::string bytes =
        read_regular_file(entry.artifact_path, "installed stage artifact");
    if (codegen::sha256_hex(bytes) != artifact.at("sha256").get<std::string>())
        throw JitManifestError(
            "installed stage artifact digest does not match the manifest");
    require_installed_artifact_structure(
        entry.artifact_path, entry.manifest, bytes);
    return entry;
}

} // namespace symmetrix::stageidentity
