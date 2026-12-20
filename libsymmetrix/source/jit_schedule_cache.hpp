#pragma once

#include "jit_bundle_lookup.hpp"
#include "jit_codegen_core.hpp"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace symmetrix::execution {

// Tuning records contain data only. A missing, corrupt or unwritable cache
// leaves the caller free to measure and keep its selection in memory.
class ScheduleCache {
    using Json = nlohmann::json;
    using Path = std::filesystem::path;
    static constexpr std::size_t max_bytes = 16384;
    static constexpr const char* format = "symmetrix-schedule/1";

public:
    ScheduleCache(const std::string& module_path, const Json& identity,
        bool source_free = false)
        : identity_(identity)
        , key_(codegen::sha256_hex(codegen::canonical_json(
              Json{{"format", format}, {"identity", identity}})))
    {
        // An explicit Pipeline cache wins over the environment. Installed
        // packages and requested stage directories are read-only.
        const Path entries = Path(module_path).parent_path().parent_path();
        Path root = jitbundle::user_cache_root_from_environment();
        if (!source_free && entries.filename() == "artifacts") {
            root = entries.parent_path();
            if (root.parent_path().filename() == "targets")
                root = root.parent_path().parent_path();
        }
        if (root.empty())
            return;
        try {
            root = std::filesystem::weakly_canonical(std::filesystem::absolute(root));
            const Path directory = root / "schedules";
            auto packages = jitbundle::package_roots_from_environment();
            if (source_free && !entries.empty())
                packages.push_back(entries);
            for (const auto& package : packages) {
                const auto relative = directory.lexically_relative(
                    std::filesystem::weakly_canonical(std::filesystem::absolute(package)));
                if (!relative.empty() && *relative.begin() != "..")
                    return;
            }
            path_ = directory / (key_ + ".json");
        } catch (const std::filesystem::filesystem_error&) {
            // Resolution failures disable persistence for this module.
        }
    }

    std::string key() const { return key_; }
    std::string path() const { return path_.string(); }

    std::optional<Json> read() const
    {
#if !defined(_WIN32)
        if (!directory_ready(false))
            return std::nullopt;
        const int fd = ::open(path_.c_str(),
            O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0)
            return std::nullopt;
        struct stat info {};
        std::array<char, max_bytes> bytes;
        const bool valid = ::fstat(fd, &info) == 0 && S_ISREG(info.st_mode)
            && info.st_uid == ::getuid() && !(info.st_mode & 0077)
            && info.st_size > 0 && info.st_size <= static_cast<off_t>(max_bytes);
        const auto count = valid ? ::read(fd, bytes.data(), bytes.size()) : -1;
        ::close(fd);
        if (!valid || count != info.st_size)
            return std::nullopt;
        const auto record = Json::parse(
            bytes.data(), bytes.data() + count, nullptr, false);
        if (record.is_object() && record.contains("format") && record.at("format") == format
            && record.contains("key") && record.at("key") == key_
            && record.contains("identity") && record.at("identity") == identity_
            && record.contains("result") && record.at("result").is_object()
            && record.contains("result_sha256") && record.at("result_sha256")
                == codegen::sha256_hex(record.at("result").dump()))
            return record.at("result");
#endif
        return std::nullopt;
    }

    bool write(const Json& result) const
    {
#if !defined(_WIN32)
        if (!result.is_object() || !directory_ready(true))
            return false;
        const auto bytes = Json{{"format", format}, {"key", key_},
            {"identity", identity_}, {"result", result},
            {"result_sha256", codegen::sha256_hex(result.dump())}}.dump();
        if (bytes.size() > max_bytes)
            return false;
        // Same-directory atomic replacement also repairs malformed records.
        // Concurrent writers may race, but readers only see complete records.
        std::string temporary = path_.string() + ".XXXXXX";
        const int fd = ::mkstemp(temporary.data());
        if (fd < 0)
            return false;
        const auto count = ::write(fd, bytes.data(), bytes.size());
        const bool stored = count == static_cast<ssize_t>(bytes.size())
            && ::fsync(fd) == 0;
        if (::close(fd) == 0 && stored
            && ::rename(temporary.c_str(), path_.c_str()) == 0)
            return true;
        ::unlink(temporary.c_str());
#endif
        return false;
    }

private:
#if !defined(_WIN32)
    bool directory_ready(bool create) const
    {
        if (path_.empty())
            return false;
        const Path directory = path_.parent_path();
        const Path root = directory.parent_path();
        if (create) {
            Path partial;
            for (const auto& part : root) {
                partial /= part;
                if (::mkdir(partial.c_str(), 0700) != 0 && errno != EEXIST)
                    return false;
            }
        }
        struct stat info {};
        if (::lstat(root.c_str(), &info) != 0 || !S_ISDIR(info.st_mode)
            || info.st_uid != ::getuid() || (info.st_mode & 0022))
            return false;
        if (create && ::mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST)
            return false;
        return ::lstat(directory.c_str(), &info) == 0 && S_ISDIR(info.st_mode)
            && info.st_uid == ::getuid() && !(info.st_mode & 0077);
    }
#endif

    Json identity_;
    std::string key_;
    Path path_;
};

} // namespace symmetrix::execution
