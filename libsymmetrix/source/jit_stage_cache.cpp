#include "jit_stage_cache.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <string>
#include <string_view>

#if defined(_WIN32)
// The cache engine is a POSIX component: it publishes with an atomic
// no-replace rename, takes flock-based key locks, fsyncs the files it
// publishes, and inspects POSIX ownership. jit.py refuses standalone
// Execution JIT builds on Windows, so every entry point reports the
// unsupported platform instead of writing an unprotected entry.
#define SYMMETRIX_POSIX_JIT_CACHE 0
#else
#define SYMMETRIX_POSIX_JIT_CACHE 1

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#include <sys/utsname.h>
#endif
#endif

#if SYMMETRIX_POSIX_JIT_CACHE

namespace symmetrix::stagecache {

namespace {

// ---------------------------------------------------------------------------
// Python exception mapping
//
// jit._prepare_compiled_artifact converts every exception into a fallback
// JitResult whose first diagnostic is "<PythonTypeName>: <message>". These
// local types reproduce that text exactly.
// ---------------------------------------------------------------------------

struct JitError : std::runtime_error {
    explicit JitError(const std::string& message)
        : std::runtime_error(message)
    {
    }
    virtual const char* python_name() const noexcept { return "JitError"; }
};

struct JitManifestError : JitError {
    using JitError::JitError;
    const char* python_name() const noexcept override
    {
        return "JitManifestError";
    }
};

struct JitLockTimeout : JitError {
    using JitError::JitError;
    const char* python_name() const noexcept override
    {
        return "JitLockTimeout";
    }
};

// Python: JitPublicationUnsupported(message, lock_fallback_supported=False).
// The flag distinguishes a filesystem holding no atomic no-replace rename
// (recoverable through the explicit lock-fallback publication mode) from a
// platform where the rename is unsupported outright.
struct JitPublicationUnsupported : JitError {
    explicit JitPublicationUnsupported(
        const std::string& message, bool lock_fallback_supported = false)
        : JitError(message)
        , lock_fallback_supported(lock_fallback_supported)
    {
    }
    const char* python_name() const noexcept override
    {
        return "JitPublicationUnsupported";
    }
    bool lock_fallback_supported = false;
};

// "<PythonTypeName>: <message>" for the in-flight exception.
std::string python_exception_text()
{
    try {
        throw;
    } catch (const JitError& error) {
        return std::string(error.python_name()) + ": " + error.what();
    } catch (const codegen::JitManifestError& error) {
        return std::string("JitManifestError: ") + error.what();
    } catch (const std::invalid_argument& error) {
        return std::string("ValueError: ") + error.what();
    } catch (const std::system_error& error) {
        // Python raises OSError(errno, strerror, filename).
        return "OSError: [Errno " + std::to_string(error.code().value())
            + "] " + error.code().message() + ": " + error.code().message()
            + " '" + std::string(error.what()) + "'";
    } catch (const std::exception& error) {
        return std::string("RuntimeError: ") + error.what();
    } catch (...) {
        return "RuntimeError: unknown failure";
    }
}

// The bare message for JitResult.reason (Python: str(exc)).
std::string python_exception_message()
{
    try {
        throw;
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "unknown failure";
    }
}

// ---------------------------------------------------------------------------
// Small POSIX/file helpers (jit.py:1539-1575)
// ---------------------------------------------------------------------------

double monotonic_seconds()
{
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double wall_seconds()
{
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string hostname()
{
    char buffer[256] = {0};
    if (::gethostname(buffer, sizeof(buffer) - 1) != 0)
        return "";
    return buffer;
}

// Python: re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname()) or "host"
// (jit.py:1579).
std::string sanitized_hostname()
{
    std::string name = hostname();
    for (char& character : name) {
        const auto byte = static_cast<unsigned char>(character);
        const bool allowed = (byte >= 'A' && byte <= 'Z')
            || (byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9')
            || byte == '_' || byte == '.' || byte == '-';
        if (!allowed)
            character = '_';
    }
    return name.empty() ? std::string("host") : name;
}

// uuid4().hex-shaped uniqueness tags (Python uses uuid.uuid4().hex for lock
// tokens, staging names, publication ids, and quarantine names).
std::string uuid4_hex()
{
    return codegen::generate_publication_id();
}

bool exists_or_link(const std::filesystem::path& path)
{
    std::error_code error;
    return std::filesystem::exists(path, error)
        || std::filesystem::is_symlink(path, error);
}

// mkdir -p with mode 0700 on every created component
// (Python: Path.mkdir(parents=True, exist_ok=True, mode=0o700)).
void mkdir_private(const std::filesystem::path& path)
{
    std::filesystem::path partial;
    for (const auto& part : path) {
        partial = partial.empty() ? part : partial / part;
        if (partial == "/")
            continue;
        if (::mkdir(partial.c_str(), 0700) == 0 || errno == EEXIST)
            continue;
        throw JitError(
            std::string("could not create JIT cache directory ")
            + partial.string() + ": " + std::strerror(errno));
    }
}

// Python: _remove_cache_path (jit.py:1760-1764) — rmtree for directories,
// unlink otherwise, errors ignored.
void remove_path(const std::filesystem::path& path)
{
    std::error_code error;
    if (std::filesystem::is_directory(path, error)
        && !std::filesystem::is_symlink(path, error))
        std::filesystem::remove_all(path, error);
    else
        std::filesystem::remove(path, error);
}

// Python: _write_bytes/_write_text + flush/fsync. Published entries are
// owner-only, exactly like jit's fchmod(0o600) on every file it writes.
void write_file(const std::filesystem::path& path, const std::string& bytes)
{
    const int descriptor = ::open(
        path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (descriptor < 0)
        throw JitError(
            std::string("could not write ") + path.string() + ": "
            + std::strerror(errno));
    std::size_t written = 0;
    while (written < bytes.size()) {
        const ssize_t chunk = ::write(
            descriptor, bytes.data() + written, bytes.size() - written);
        if (chunk < 0) {
            const int failure = errno;
            ::close(descriptor);
            throw JitError(
                std::string("could not write ") + path.string() + ": "
                + std::strerror(failure));
        }
        written += static_cast<std::size_t>(chunk);
    }
    ::fsync(descriptor);
    ::close(descriptor);
}

// Python: _fsync_path (jit.py:1561-1566).
void fsync_path(const std::filesystem::path& path)
{
    const int descriptor = ::open(path.c_str(), O_RDONLY);
    if (descriptor < 0)
        throw JitError(
            std::string("could not fsync ") + path.string() + ": "
            + std::strerror(errno));
    ::fsync(descriptor);
    ::close(descriptor);
}

// Python: _fsync_directory (jit.py:1569-1575).
void fsync_directory(const std::filesystem::path& path)
{
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_DIRECTORY);
    if (descriptor < 0)
        throw JitError(
            std::string("could not fsync directory ") + path.string() + ": "
            + std::strerror(errno));
    ::fsync(descriptor);
    ::close(descriptor);
}

std::string read_file(const std::filesystem::path& path, bool& ok)
{
    const int descriptor = ::open(path.c_str(), O_RDONLY);
    if (descriptor < 0) {
        ok = false;
        return {};
    }
    std::string contents;
    char buffer[4096];
    for (;;) {
        const ssize_t chunk = ::read(descriptor, buffer, sizeof(buffer));
        if (chunk < 0) {
            const int failure = errno;
            ::close(descriptor);
            errno = failure;
            ok = false;
            return {};
        }
        if (chunk == 0)
            break;
        contents.append(buffer, static_cast<std::size_t>(chunk));
    }
    ::close(descriptor);
    ok = true;
    return contents;
}

// ---------------------------------------------------------------------------
// Cache-root trust boundary (jit.py:611-716)
// ---------------------------------------------------------------------------

bool trust_shared_cache()
{
    // Python: _trust_shared_cache is an exact opt-in ("1"); any other value,
    // including the legacy "true"/"yes" spellings, does not admit a foreign
    // owner's cache.
    const char* value = ::getenv("SYMMETRIX_JIT_TRUST_SHARED_CACHE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// The resolved (symlink-following) absolute spelling of a path
// (Python: Path(...).resolve()).
std::string resolved_path(const std::filesystem::path& path)
{
    std::error_code ignored;
    const auto canonical = std::filesystem::weakly_canonical(path, ignored);
    return ignored ? path.string() : canonical.string();
}

// Python: _cache_root_metadata / _artifacts_directory_metadata — resolved
// stat, or nullopt when the path is absent.
std::optional<struct ::stat> path_metadata(
    const std::filesystem::path& path, const char* not_a_directory_message)
{
    struct ::stat metadata { };
    if (::stat(path.c_str(), &metadata) != 0) {
        if (errno == ENOENT)
            return std::nullopt;
        throw JitError(
            "could not inspect JIT cache path " + path.string() + ": "
            + std::strerror(errno));
    }
    if (!S_ISDIR(metadata.st_mode))
        throw JitError(not_a_directory_message);
    return metadata;
}

// Python: _validate_cache_path_trust. Cached artifacts are executable code:
// a path another local user can replace or modify is rejected, and a foreign
// owner is admitted only through the explicit shared-cache opt-in.
void validate_cache_path_trust(
    const std::filesystem::path& path, const struct ::stat& metadata,
    const char* label)
{
    const unsigned mode = metadata.st_mode & 07777;
    if ((mode & (S_IWGRP | S_IWOTH)) != 0)
        throw JitError(
            std::string("Execution JIT ") + label + " "
            + resolved_path(path) + " is writable by group or other");
    if (metadata.st_uid != ::getuid() && !trust_shared_cache())
        throw JitError(
            std::string("Execution JIT ") + label + " "
            + resolved_path(path) + " is owned by uid "
            + std::to_string(metadata.st_uid)
            + "; set SYMMETRIX_JIT_TRUST_SHARED_CACHE=1 to trust a read-only "
              "shared cache");
}

// Python: _validate_existing_cache_path. stat() follows links, then the path
// itself is rejected when it is a symbolic link (unless the caller follows
// the cache-root link deliberately).
void validate_existing_cache_path(
    const std::filesystem::path& path, const char* label, bool directory,
    bool follow_symlink = false)
{
    struct ::stat metadata { };
    if (::stat(path.c_str(), &metadata) != 0) {
        if (errno == ENOENT)
            throw JitError(
                std::string("Execution JIT ") + label + " is missing");
        throw JitError(
            "could not inspect JIT cache path " + path.string() + ": "
            + std::strerror(errno));
    }
    const bool regular = directory ? S_ISDIR(metadata.st_mode)
                                   : S_ISREG(metadata.st_mode);
    if (!regular)
        throw JitError(
            std::string("Execution JIT ") + label + " is not a regular "
            + (directory ? "directory" : "file"));
    if (!follow_symlink) {
        struct ::stat link_metadata { };
        if (::lstat(path.c_str(), &link_metadata) == 0
            && S_ISLNK(link_metadata.st_mode))
            throw JitError(
                std::string("Execution JIT ") + label
                + " must not be a symbolic link");
    }
    validate_cache_path_trust(path, metadata, label);
}

// Python: _ensure_reusable_cache_root. Returns false when the root does not
// exist yet; an existing root and its artifacts directory must be
// owner-controlled before any cached artifact is reused.
bool ensure_reusable_cache_root(const std::filesystem::path& path)
{
    const auto metadata = path_metadata(
        path, "Execution JIT cache root is not a directory");
    if (!metadata)
        return false;
    validate_cache_path_trust(path, *metadata, "cache root");
    const auto artifacts = path_metadata(
        path / "artifacts", "Execution JIT artifacts path is not a directory");
    if (artifacts)
        validate_cache_path_trust(
            path / "artifacts", *artifacts, "artifacts directory");
    return true;
}

// Python: _ensure_cache_root. Creates the root privately, then reports (or,
// with warn=false, only establishes) the owner-controlled boundary the
// publication path needs.
void ensure_cache_root(const std::filesystem::path& path, bool warn)
{
    mkdir_private(path);
    const auto metadata = path_metadata(
        path, "Execution JIT cache root is not a directory");
    if (!metadata)
        throw JitError("Execution JIT cache root is unavailable");
    if (warn)
        validate_cache_path_trust(path, *metadata, "cache root");
}

// ---------------------------------------------------------------------------
// Lock owners (jit.py:1347-1381)
// ---------------------------------------------------------------------------

nlohmann::json read_owner_json(const std::filesystem::path& path)
{
    bool ok = false;
    const std::string text = read_file(path, ok);
    if (!ok || text.find_first_not_of(" \t\r\n") == std::string::npos)
        return nlohmann::json();
    try {
        const nlohmann::json value = nlohmann::json::parse(text);
        if (value.is_object())
            return value;
    } catch (const nlohmann::json::exception&) {
    }
    return nlohmann::json();
}

// Python: _owner_is_stale (jit.py:1347-1364). A missing/non-numeric
// created_at (with booleans passing as 1.0, because Python bool is an int)
// or a dead/invalid pid is stale; an owner on another host is never stale
// (its pid cannot be probed); PermissionError from kill means alive.
bool owner_is_stale(const nlohmann::json& owner, double stale_age)
{
    if (!owner.is_object())
        return true;
    const auto created_at = owner.find("created_at");
    double timestamp = 0.0;
    if (created_at == owner.end() || created_at->is_boolean())
        timestamp = 1.0;
    else if (created_at->is_number())
        timestamp = created_at->get<double>();
    else
        return true;
    if (wall_seconds() - timestamp >= stale_age)
        return true;
    const auto owner_host = owner.find("hostname");
    if (owner_host == owner.end() || !owner_host->is_string()
        || owner_host->get_ref<const std::string&>() != hostname())
        return false;
    const auto pid = owner.find("pid");
    if (pid == owner.end() || pid->is_boolean()
        || !(pid->is_number_integer() || pid->is_number_unsigned()))
        return true;
    const long long owner_pid = pid->get<long long>();
    if (owner_pid <= 0)
        return true;
    if (::kill(static_cast<pid_t>(owner_pid), 0) != 0) {
        if (errno == ESRCH)
            return true;
        if (errno == EPERM)
            return false;
        // Python lets any other OSError escape; treat as not stale here and
        // surface the failure through the caller's error handling.
        return false;
    }
    return false;
}

// Python: _owner_description (jit.py:1375-1381).
std::string owner_description(const nlohmann::json& owner)
{
    if (!owner.is_object() || owner.empty())
        return "unknown owner";
    const auto field = [&owner](const char* name) -> std::string {
        const auto entry = owner.find(name);
        if (entry == owner.end())
            return "?";
        if (entry->is_string())
            return entry->get_ref<const std::string&>();
        return codegen::python_json_dumps(*entry);
    };
    return "pid=" + field("pid") + " host=" + field("hostname")
        + " created_at=" + field("created_at");
}

nlohmann::json make_owner_json()
{
    nlohmann::json owner;
    owner["pid"] = static_cast<long long>(::getpid());
    owner["hostname"] = hostname();
    owner["created_at"] = wall_seconds();
    owner["token"] = uuid4_hex();
    return owner;
}

// ---------------------------------------------------------------------------
// POSIX key lock (jit.py:1384-1443)
// ---------------------------------------------------------------------------

class ScopedKeyLock {
public:
    static std::unique_ptr<ScopedKeyLock> acquire(
        const std::filesystem::path& path, double timeout, double stale_age,
        std::vector<std::string>& diagnostics)
    {
        // Python: _cache_key_lock's argument validation (jit.py:1524-1528).
        if (timeout < 0)
            throw std::invalid_argument("lock_timeout must be nonnegative");
        if (stale_age <= 0)
            throw std::invalid_argument("stale_lock_age must be positive");
        mkdir_private(path.parent_path());

        const int descriptor = ::open(
            path.c_str(), O_RDWR | O_CREAT | O_APPEND, 0600);
        if (descriptor < 0)
            throw JitError(
                std::string("could not open JIT lock ") + path.string() + ": "
                + std::strerror(errno));
        ::fchmod(descriptor, 0600);

        const double deadline = monotonic_seconds() + timeout;
        for (;;) {
            if (::flock(descriptor, LOCK_EX | LOCK_NB) == 0)
                break;
            if (errno == EINTR)
                continue;
            if (errno != EWOULDBLOCK && errno != EAGAIN) {
                const int failure = errno;
                ::close(descriptor);
                throw std::system_error(
                    failure, std::generic_category(), path.string());
            }
            const double now = monotonic_seconds();
            if (now >= deadline) {
                const nlohmann::json owner = read_owner_json(path);
                ::close(descriptor);
                throw JitLockTimeout(
                    "timed out waiting for Execution JIT cache lock ("
                    + owner_description(owner) + ")");
            }
            const double remaining = deadline - now;
            std::this_thread::sleep_for(
                std::chrono::duration<double>(std::min(0.05, std::max(0.0, remaining))));
        }

        // Report the previous holder exactly like jit.py:1412-1422. flock
        // self-releases when the holder dies, so this is diagnostics only —
        // there is no takeover on the POSIX path.
        const std::string previous_text = read_fd_all(descriptor);
        nlohmann::json previous;
        if (previous_text.find_first_not_of(" \t\r\n")
            != std::string::npos) {
            try {
                previous = nlohmann::json::parse(previous_text);
            } catch (const nlohmann::json::exception&) {
                previous = nlohmann::json();
            }
        }
        if (previous.is_object()) {
            const char* kind =
                owner_is_stale(previous, stale_age) ? "stale" : "orphaned";
            diagnostics.push_back(
                std::string("recovered ") + kind
                + " JIT lock owner: " + owner_description(previous));
        }

        const std::string owner_text =
            codegen::python_json_dumps(make_owner_json());
        if (::lseek(descriptor, 0, SEEK_SET) < 0
            || ::ftruncate(descriptor, 0) != 0
            || ::write(descriptor, owner_text.data(), owner_text.size())
                != static_cast<ssize_t>(owner_text.size())) {
            const int failure = errno;
            ::close(descriptor);
            throw JitError(
                std::string("could not record JIT lock owner: ")
                + std::strerror(failure));
        }
        ::fsync(descriptor);

        return std::unique_ptr<ScopedKeyLock>(
            new ScopedKeyLock(descriptor));
    }

    ~ScopedKeyLock() { release(); }

    ScopedKeyLock(const ScopedKeyLock&) = delete;
    ScopedKeyLock& operator=(const ScopedKeyLock&) = delete;

    void release()
    {
        if (descriptor_ < 0)
            return;
        // Python truncates and fsyncs the empty owner before unlocking
        // (jit.py:1436-1441).
        ::lseek(descriptor_, 0, SEEK_SET);
        ::ftruncate(descriptor_, 0);
        ::fsync(descriptor_);
        ::flock(descriptor_, LOCK_UN);
        ::close(descriptor_);
        descriptor_ = -1;
    }

private:
    explicit ScopedKeyLock(int descriptor)
        : descriptor_(descriptor)
    {
    }

    static std::string read_fd_all(int descriptor)
    {
        std::string contents;
        if (::lseek(descriptor, 0, SEEK_SET) < 0)
            return contents;
        char buffer[4096];
        for (;;) {
            const ssize_t chunk = ::read(descriptor, buffer, sizeof(buffer));
            if (chunk <= 0)
                break;
            contents.append(buffer, static_cast<std::size_t>(chunk));
        }
        return contents;
    }

    int descriptor_ = -1;
};

// ---------------------------------------------------------------------------
// Staging (jit.py:1578-1589)
// ---------------------------------------------------------------------------

std::filesystem::path create_staging_directory(
    const std::filesystem::path& root, const std::string& cache_key)
{
    const std::string host = sanitized_hostname();
    for (int attempt = 0; attempt < 8; ++attempt) {
        const std::filesystem::path candidate =
            root / ("." + cache_key.substr(0, 16) + "-" + host + "-"
                    + std::to_string(::getpid()) + "-" + uuid4_hex());
        if (::mkdir(candidate.c_str(), 0700) == 0)
            return candidate;
        if (errno != EEXIST)
            throw JitError(
                std::string("could not create JIT staging directory ")
                + candidate.string() + ": " + std::strerror(errno));
    }
    throw JitError("could not create a unique JIT staging directory");
}

bool process_exists(long pid)
{
    if (pid <= 0)
        return true;
    if (::kill(static_cast<pid_t>(pid), 0) == 0)
        return true;
    return errno == EPERM;
}

// A crashed prepare can leave its private staging directory behind. Remove
// only this key's leftovers whose owning pid is gone; live and foreign-key
// staging directories are never touched. Publication remains atomic, so an
// abandoned staging directory can never be admitted as an entry first.
void remove_abandoned_staging_directories(
    const std::filesystem::path& root, const std::string& cache_key,
    std::vector<std::string>& diagnostics)
{
    if (cache_key.size() < 16)
        return;
    const std::filesystem::path staging = root / ".staging";
    std::error_code error;
    if (!std::filesystem::is_directory(staging, error))
        return;
    const std::string prefix =
        "." + cache_key.substr(0, 16) + "-" + sanitized_hostname() + "-";
    std::filesystem::directory_iterator iterator(staging, error);
    if (error)
        return;
    for (const auto& item : iterator) {
        const std::string name = item.path().filename().string();
        if (name.size() <= prefix.size()
            || name.compare(0, prefix.size(), prefix) != 0)
            continue;
        const std::string suffix = name.substr(prefix.size());
        const auto dash = suffix.find('-');
        if (dash == std::string::npos)
            continue;
        const std::string pid_text = suffix.substr(0, dash);
        if (pid_text.empty()
            || pid_text.find_first_not_of("0123456789") != std::string::npos)
            continue;
        long pid = 0;
        try {
            pid = std::stol(pid_text);
        } catch (const std::exception&) {
            continue;
        }
        if (pid == static_cast<long>(::getpid()) || process_exists(pid))
            continue;
        std::error_code remove_error;
        std::filesystem::remove_all(item.path(), remove_error);
        if (!remove_error)
            diagnostics.push_back(
                "removed abandoned JIT staging directory "
                + item.path().string());
    }
}

// ---------------------------------------------------------------------------
// No-replace publication
// ---------------------------------------------------------------------------

// Python pins the raw syscall number per Linux architecture and prefers the
// libc renameat2 symbol when present; calling the syscall directly with the
// same numbers is behaviorally identical and avoids glibc-version guards.
// Darwin publishes through renameatx_np(RENAME_EXCL); every other platform
// reports the unsupported publication explicitly.
constexpr unsigned kRenameNoreplace = 1;
#if defined(__linux__)
#  if defined(__x86_64__) || defined(__amd64__)
#    define SYMMETRIX_RENAMEAT2_SYSCALL 316
#  elif defined(__aarch64__) || defined(__arm64__)
#    define SYMMETRIX_RENAMEAT2_SYSCALL 276
#  endif
#endif

#if defined(__APPLE__)
// Python: jit._darwin_renameatx_np.
extern "C" int renameatx_np(const char*, int, const char*, int, unsigned int);
constexpr int kDarwinAtFdCwd = -2;
constexpr unsigned kDarwinRenameExcl = 0x00000004;
#endif

enum class RenameFailureKind {
    // The rename succeeded or lost the race; not an error.
    published,
    exists,
    // The filesystem/host cannot provide the atomic rename; recoverable only
    // through the explicit lock-fallback mode.
    unsupported_recoverable,
    // The two directories are on different filesystems: no publication mode
    // can succeed.
    unsupported_permanent,
    // Any other errno: an ordinary OSError.
    failed,
};

// Python: jit._publish_directory_no_replace's errno arm. One classification
// feeds both the thrown exception and the prepare path's decision, so the
// recoverable/refuse split cannot drift.
RenameFailureKind classify_rename_failure(int error)
{
    if (error == EEXIST)
        return RenameFailureKind::exists;
    if (error == EXDEV)
        return RenameFailureKind::unsupported_permanent;
    // ENOTSUP and EOPNOTSUPP are the same value on Linux and glibc; both are
    // listed because a platform may define only one.
    if (error == ENOSYS || error == EINVAL || error == ENOTSUP
        || error == EOPNOTSUPP)
        return RenameFailureKind::unsupported_recoverable;
    return RenameFailureKind::failed;
}

std::string rename_failure_message(RenameFailureKind kind)
{
    switch (kind) {
        case RenameFailureKind::unsupported_recoverable:
            return "the JIT cache filesystem does not support atomic "
                   "no-replace rename";
        case RenameFailureKind::unsupported_permanent:
            return "JIT staging and artifact directories are on different "
                   "filesystems";
        case RenameFailureKind::exists:
            return "another process already published the JIT artifact";
        case RenameFailureKind::published:
            return std::string();
        case RenameFailureKind::failed:
        default:
            return "JIT publication rename failed";
    }
}

const char* rename_failure_kind_name(RenameFailureKind kind)
{
    switch (kind) {
        case RenameFailureKind::published:
            return "published";
        case RenameFailureKind::exists:
            return "exists";
        case RenameFailureKind::unsupported_recoverable:
            return "unsupported-recoverable";
        case RenameFailureKind::unsupported_permanent:
            return "unsupported-permanent";
        case RenameFailureKind::failed:
        default:
            return "failed";
    }
}

// Test-only failure injection: SYMMETRIX_JIT_TEST_RENAME_FAILURE names an
// errno the publication must behave as if the rename returned. Unset in every
// production process.
std::optional<int> injected_rename_failure()
{
    const char* raw = ::getenv("SYMMETRIX_JIT_TEST_RENAME_FAILURE");
    if (raw == nullptr || *raw == '\0')
        return std::nullopt;
    const std::string text(raw);
    std::size_t consumed = 0;
    int value = 0;
    try {
        value = std::stoi(text, &consumed);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (consumed != text.size() || value <= 0)
        return std::nullopt;
    return value;
}

bool publish_directory_no_replace(
    const std::filesystem::path& source,
    const std::filesystem::path& destination)
{
    int failure = 0;
    const auto injected = injected_rename_failure();
    if (injected.has_value()) {
        failure = *injected;
    } else {
#if defined(SYMMETRIX_RENAMEAT2_SYSCALL)
        const long result = ::syscall(
            SYMMETRIX_RENAMEAT2_SYSCALL, static_cast<int>(AT_FDCWD),
            source.c_str(), static_cast<int>(AT_FDCWD), destination.c_str(),
            kRenameNoreplace);
        if (result == 0)
            return true;
        failure = errno;
#elif defined(__APPLE__)
        if (::renameatx_np(
                source.c_str(), kDarwinAtFdCwd, destination.c_str(),
                kDarwinAtFdCwd, kDarwinRenameExcl)
            == 0)
            return true;
        failure = errno;
#else
        // Python messages for unsupported platforms (jit.py's publication
        // arm): a Linux architecture without a pinned syscall number, or any
        // platform that is neither Linux nor macOS.
        (void)source;
        (void)destination;
        std::string machine = "unknown";
#  if defined(__linux__)
        struct ::utsname names { };
        if (::uname(&names) == 0 && names.machine[0] != '\0')
            machine = names.machine;
        throw JitPublicationUnsupported(
            "direct renameat2 syscall publication is unsupported on Linux "
            "architecture '" + machine + "'");
#  else
        throw JitPublicationUnsupported(
            "atomic no-replace JIT publication requires Linux or macOS");
#  endif
#endif
    }

    switch (classify_rename_failure(failure)) {
        case RenameFailureKind::exists:
            return false;
        case RenameFailureKind::unsupported_recoverable:
        case RenameFailureKind::unsupported_permanent:
            throw JitPublicationUnsupported(
                rename_failure_message(classify_rename_failure(failure)),
                classify_rename_failure(failure)
                    == RenameFailureKind::unsupported_recoverable);
        case RenameFailureKind::failed:
            throw std::system_error(
                failure, std::generic_category(), destination.string());
        case RenameFailureKind::published:
        default:
            return true;
    }
}

// Python: jit._jit_publication_mode. "lock-fallback" is the explicit degraded
// mode for filesystems without an atomic no-replace rename.
std::string publication_mode()
{
    const char* raw = ::getenv("SYMMETRIX_JIT_PUBLISH");
    const std::string selected =
        raw == nullptr ? std::string("atomic") : std::string(raw);
    if (selected != "atomic" && selected != "lock-fallback")
        throw std::invalid_argument(
            "SYMMETRIX_JIT_PUBLISH must be 'atomic' or 'lock-fallback'");
    return selected;
}

// Python: jit._publish_directory_with_lock_file. A destination-adjacent
// exclusive lock file, token-checked on release, then one ordinary rename.
// The degraded mode has a small cross-process race window that the atomic
// path does not.
bool publish_directory_with_lock_file(
    const std::filesystem::path& source,
    const std::filesystem::path& destination, double timeout,
    double stale_age, std::vector<std::string>& diagnostics)
{
    const std::filesystem::path lock_path =
        destination.parent_path()
        / ("." + destination.filename().string() + ".publish.lock");
    const std::string token = uuid4_hex();
    nlohmann::json owner = make_owner_json();
    owner["token"] = token;
    const std::string payload = codegen::python_json_dumps(owner) + "\n";
    const double deadline = monotonic_seconds() + timeout;
    int descriptor = -1;
    while (descriptor < 0) {
        descriptor = ::open(
            lock_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
        if (descriptor >= 0)
            break;
        const int failure = errno;
        if (failure != EEXIST) {
            throw std::system_error(
                failure, std::generic_category(), lock_path.string());
        }
        if (exists_or_link(destination))
            return false;
        const nlohmann::json previous = read_owner_json(lock_path);
        bool stale = false;
        if (!previous.is_null()) {
            stale = owner_is_stale(previous, stale_age);
        } else {
            struct ::stat metadata { };
            if (::stat(lock_path.c_str(), &metadata) != 0) {
                // Released between open and stat; retry immediately
                // (Python: FileNotFoundError -> continue).
                if (errno == ENOENT)
                    continue;
                throw JitError(
                    "could not inspect JIT publication lock "
                    + lock_path.string() + ": " + std::strerror(errno));
            }
            stale = wall_seconds() - metadata.st_mtime >= stale_age;
        }
        if (stale) {
            if (::unlink(lock_path.c_str()) != 0 && errno != ENOENT)
                continue;
            diagnostics.push_back(
                "recovered stale JIT publication lock owner: "
                + owner_description(previous));
            continue;
        }
        const double now = monotonic_seconds();
        if (now >= deadline)
            throw JitLockTimeout(
                "timed out waiting for degraded JIT publication lock ("
                + owner_description(previous) + ")");
        const double remaining = deadline - now;
        std::this_thread::sleep_for(
            std::chrono::duration<double>(
                std::min(0.05, std::max(0.0, remaining))));
    }

    try {
        std::size_t written = 0;
        while (written < payload.size()) {
            const ssize_t chunk = ::write(
                descriptor, payload.data() + written,
                payload.size() - written);
            if (chunk <= 0) {
                if (chunk < 0 && errno == EINTR)
                    continue;
                throw std::system_error(
                    errno == 0 ? EIO : errno, std::generic_category(),
                    "could not write JIT publication lock owner");
            }
            written += static_cast<std::size_t>(chunk);
        }
        ::fsync(descriptor);
    } catch (...) {
        ::close(descriptor);
        ::unlink(lock_path.c_str());
        throw;
    }
    ::close(descriptor);

    bool published = false;
    struct LockFileRelease {
        const std::filesystem::path& path;
        const std::string& token;
        ~LockFileRelease()
        {
            // Python removes the lock only while it still owns the token.
            const nlohmann::json current = read_owner_json(path);
            if (current.is_object() && current.contains("token")
                && current["token"].is_string()
                && current["token"].get_ref<const std::string&>() == token)
                ::unlink(path.c_str());
        }
    } release {lock_path, token};
    if (exists_or_link(destination))
        return false;
    if (::rename(source.c_str(), destination.c_str()) != 0) {
        const int failure = errno;
        if (failure == EEXIST || failure == ENOTEMPTY)
            return false;
        throw std::system_error(
            failure, std::generic_category(), destination.string());
    }
    published = true;
    return published;
}

// ---------------------------------------------------------------------------
// Quarantine
// ---------------------------------------------------------------------------

std::optional<std::filesystem::path> quarantine_invalid_entry(
    const std::filesystem::path& entry,
    const std::filesystem::path& cache_root,
    std::vector<std::string>& diagnostics)
{
    if (!exists_or_link(entry))
        return std::nullopt;
    const std::filesystem::path quarantine_root = cache_root / ".invalid";
    mkdir_private(quarantine_root);
    const std::filesystem::path quarantine =
        quarantine_root
        / (entry.filename().string() + "-" + uuid4_hex());
    if (::rename(entry.c_str(), quarantine.c_str()) != 0)
        throw std::system_error(
            errno, std::generic_category(), quarantine.string());
    fsync_directory(entry.parent_path());
    fsync_directory(quarantine_root);
    diagnostics.push_back(
        "quarantined invalid JIT cache entry at " + quarantine.string());
    return quarantine;
}

// ---------------------------------------------------------------------------
// Entry validation and result assembly (jit.py:1734-1784)
// ---------------------------------------------------------------------------

struct ValidatedEntry {
    nlohmann::json manifest;
    std::filesystem::path artifact_path;
    std::filesystem::path manifest_path;
};

ValidatedEntry validated_entry(
    const std::filesystem::path& entry, const std::string& cache_key,
    const nlohmann::json& inputs)
{
    // Python: _validated_entry. An absent entry is reported through
    // validate_jit_manifest's JitManifestError so the cache-miss control flow
    // stays identical; an existing entry must sit inside an owner-controlled
    // root with no replaceable component before its manifest is trusted.
    if (!exists_or_link(entry))
        codegen::validate_manifest(entry, cache_key, inputs);
    const std::filesystem::path cache_root = entry.parent_path().parent_path();
    validate_existing_cache_path(
        cache_root, "cache root", true, true);
    validate_existing_cache_path(
        entry.parent_path(), "artifacts directory", true);
    validate_existing_cache_path(entry, "artifact entry", true);
    // codegen::validate_manifest throws codegen::JitManifestError with the
    // Python JitManifestError messages; genuine read failures surface as
    // plain std::runtime_error and escape the re-check catches (OSError).
    ValidatedEntry result;
    result.manifest = codegen::validate_manifest(entry, cache_key, inputs);
    result.artifact_path =
        entry / result.manifest.at("artifact").get_ref<const std::string&>();
    result.manifest_path = entry / "manifest.json";
    const std::filesystem::path source_path =
        entry / result.manifest.at("source").get_ref<const std::string&>();
    validate_existing_cache_path(
        result.manifest_path, "manifest", false);
    validate_existing_cache_path(
        source_path, "cached source", false);
    validate_existing_cache_path(
        result.artifact_path, "compiled artifact", false);
    return result;
}

// The native engine and the Python caller must agree on the combined JIT
// generation before any artifact is published or reused: a mismatch means one
// side would cache code the other side cannot consume.
void require_generation(const std::optional<long long>& expected)
{
    if (!expected.has_value())
        return;
    if (*expected == static_cast<long long>(codegen::jit_generation_version))
        return;
    throw JitError(
        "JIT generation mismatch: the caller requires generation "
        + std::to_string(*expected)
        + " but this native build publishes generation "
        + std::to_string(codegen::jit_generation_version));
}

PrepareResult result_from_entry(
    const std::string& status, const std::string& cache_key,
    const std::filesystem::path& entry, const nlohmann::json& inputs,
    const std::vector<std::string>& diagnostics)
{
    const ValidatedEntry validated = validated_entry(entry, cache_key, inputs);
    PrepareResult result;
    result.status = status;
    result.cache_key = cache_key;
    result.entry_path = entry;
    result.artifact_path = validated.artifact_path;
    result.manifest_path = validated.manifest_path;
    result.manifest = validated.manifest;
    result.diagnostics = diagnostics;
    result.reason = std::nullopt;
    return result;
}

// Source-keyed stage entry admission: trust the paths first, then let the one
// source-identity implementation recompute the stage key from the stored
// source and check the artifact digest. A request-keyed record in the same
// place fails the format check, so stale entries never admit.
stageidentity::LocalEntry validated_source_entry(
    const std::filesystem::path& entry, const std::string& stage_key,
    const std::string& expected_target)
{
    if (!exists_or_link(entry))
        throw codegen::JitManifestError(
            "JIT cached source entry is missing");
    const std::filesystem::path cache_root = entry.parent_path().parent_path();
    validate_existing_cache_path(cache_root, "cache root", true, true);
    validate_existing_cache_path(
        entry.parent_path(), "artifacts directory", true);
    validate_existing_cache_path(entry, "artifact entry", true);
    const stageidentity::LocalEntry local =
        stageidentity::validate_local_entry(entry, stage_key, expected_target);
    validate_existing_cache_path(local.manifest_path, "manifest", false);
    validate_existing_cache_path(local.source_path, "cached source", false);
    validate_existing_cache_path(local.artifact_path, "compiled artifact", false);
    return local;
}

SourcePrepareResult source_result_from_entry(
    const std::string& status, const stageidentity::SourceIdentity& identity,
    const std::filesystem::path& entry,
    const std::vector<std::string>& diagnostics,
    const std::string& expected_target)
{
    const stageidentity::LocalEntry local =
        validated_source_entry(entry, identity.stage_key, expected_target);
    SourcePrepareResult result;
    result.status = status;
    result.identity = local.identity;
    result.entry_path = entry;
    result.artifact_path = local.artifact_path;
    result.manifest_path = local.manifest_path;
    result.manifest = local.manifest;
    result.diagnostics = diagnostics;
    result.reason = std::nullopt;
    return result;
}

// Python dict/list equality on parsed JSON: numbers compare numerically
// across int/float, and True/False compare equal to 1/0 (Python bool is an
// int); distinct JSON types never compare equal. Used for the
// newer-publication check in stage_cache_quarantine (jit.py:1829).
bool python_json_equal(const nlohmann::json& left, const nlohmann::json& right)
{
    if (left.is_object() && right.is_object()) {
        if (left.size() != right.size())
            return false;
        for (auto iterator = left.begin(); iterator != left.end(); ++iterator) {
            const auto entry = right.find(iterator.key());
            if (entry == right.end())
                return false;
            if (!python_json_equal(iterator.value(), *entry))
                return false;
        }
        return true;
    }
    if (left.is_array() && right.is_array()) {
        if (left.size() != right.size())
            return false;
        for (std::size_t index = 0; index < left.size(); ++index)
            if (!python_json_equal(left[index], right[index]))
                return false;
        return true;
    }
    const bool left_bool = left.is_boolean();
    const bool right_bool = right.is_boolean();
    if (left_bool || right_bool) {
        if (left_bool && right_bool)
            return left.get<bool>() == right.get<bool>();
        const nlohmann::json& boolean = left_bool ? left : right;
        const nlohmann::json& number = left_bool ? right : left;
        if (!number.is_number())
            return false;
        const long long as_int = boolean.get<bool>() ? 1 : 0;
        if (number.is_number_float())
            return static_cast<double>(as_int) == number.get<double>();
        return as_int == number.get<long long>();
    }
    if (left.is_number() && right.is_number()) {
        // Exact for int64/double under long double (64+ mantissa bits),
        // matching CPython's exact int/float comparison.
        const long double left_number =
            left.is_number_float()
            ? static_cast<long double>(left.get<double>())
            : static_cast<long double>(left.get<long long>());
        const long double right_number =
            right.is_number_float()
            ? static_cast<long double>(right.get<double>())
            : static_cast<long double>(right.get<long long>());
        return left_number == right_number;
    }
    return left == right;
}

} // namespace

// Python: jit._prepare_compiled_artifact's JitPublicationUnsupported arm. The
// atomic mode refuses a recoverable capability failure and names the opt-in;
// the lock-fallback mode accepts it; a permanent failure is refused in both.
std::string publication_action(
    const std::string& mode, bool lock_fallback_supported)
{
    if (mode == "lock-fallback" && lock_fallback_supported)
        return "fallback";
    if (lock_fallback_supported)
        return "refuse-with-lock-fallback-hint";
    return "refuse";
}

RenameFailureReport rename_failure_report(int error)
{
    const RenameFailureKind kind = classify_rename_failure(error);
    RenameFailureReport report;
    report.kind = rename_failure_kind_name(kind);
    report.message = rename_failure_message(kind);
    report.lock_fallback_supported =
        kind == RenameFailureKind::unsupported_recoverable;
    return report;
}

// ---------------------------------------------------------------------------
// stage_cache_probe — the reuse-only arm of the same orchestration
// ---------------------------------------------------------------------------

std::optional<PrepareResult> stage_cache_probe(const PrepareRequest& request)
{
    std::vector<std::string> diagnostics;
    try {
        require_generation(request.expected_generation_version);
        const nlohmann::json inputs =
            codegen::build_key_inputs(request.key_request);
        const std::string cache_key =
            codegen::sha256_hex(codegen::canonical_json(inputs));
        const std::filesystem::path root = request.cache_root;
        const std::filesystem::path entry = root / "artifacts" / cache_key;
        ensure_reusable_cache_root(root);
        return result_from_entry("cached", cache_key, entry, inputs, diagnostics);
    } catch (const codegen::JitManifestError&) {
        // Missing or invalid entry: the caller compiles and publishes.
        // Key-derivation and filesystem failures propagate: jit.py's arms
        // for those are the same exceptions the prepare call reports.
        return std::nullopt;
    }
}

// ---------------------------------------------------------------------------
// stage_cache_prepare — the jit.py:1865-2108 orchestration
// ---------------------------------------------------------------------------

PrepareResult stage_cache_prepare(const PrepareRequest& request)
{
    std::vector<std::string> diagnostics;
    std::string cache_key;
    std::filesystem::path staging_directory;
    bool staging_released = false;

    try {
        // Canonical key JSON (codegen::canonical_json) renders floats with
        // the C locale's decimal point via snprintf, and Python never calls
        // setlocale(LC_NUMERIC, ...): the cache path requires LC_NUMERIC=C.
        // Any embedder switching to a comma locale would derive divergent
        // cache keys silently, so pin the expectation and assert it here in
        // debug builds.
        assert(
            std::string_view(std::setlocale(LC_NUMERIC, nullptr)) == "C"
            && "LC_NUMERIC must stay C for byte-identical JIT cache keys");

        if (request.lock_timeout < 0)
            throw std::invalid_argument("lock_timeout must be nonnegative");
        if (request.stale_lock_age <= 0)
            throw std::invalid_argument("stale_lock_age must be positive");
        // jit._prepare_compiled_artifact resolves the publication mode before
        // it derives any identity, so an invalid mode fails the whole call.
        const std::string publish_mode = publication_mode();
        require_generation(request.expected_generation_version);

        // jit.py:1900-1912 — key inputs, key, entry and lock paths.
        const nlohmann::json inputs =
            codegen::build_key_inputs(request.key_request);
        cache_key = codegen::sha256_hex(codegen::canonical_json(inputs));
        const std::filesystem::path root = request.cache_root;
        const std::filesystem::path entry =
            root / "artifacts" / cache_key;
        const std::filesystem::path lock_path =
            root / "locks" / (cache_key + ".lock");

        // jit.py:1914-1923 — reuse admits an existing shared root; failures
        // only diagnose when the entry exists.
        ensure_reusable_cache_root(root);
        try {
            return result_from_entry(
                "cached", cache_key, entry, inputs, diagnostics);
        } catch (const codegen::JitManifestError& error) {
            if (exists_or_link(entry))
                diagnostics.push_back(
                    std::string("invalid cached JIT entry: ") + error.what());
        }

        // jit.py:1925-1928 — publication needs the owner-controlled root; the
        // world-writable warning was already surfaced by the reuse check.
        ensure_cache_root(root, false);
        mkdir_private(root / "artifacts");
        mkdir_private(root / ".staging");
        remove_abandoned_staging_directories(root, cache_key, diagnostics);

        // jit.py:1930-1949 — quarantine a conflicting entry under the lock.
        std::optional<std::filesystem::path> quarantine;
        if (exists_or_link(entry)) {
            const auto lock = ScopedKeyLock::acquire(
                lock_path, request.lock_timeout, request.stale_lock_age,
                diagnostics);
            try {
                PrepareResult cached = result_from_entry(
                    "cached", cache_key, entry, inputs, diagnostics);
                return cached;
            } catch (const codegen::JitManifestError& error) {
                if (exists_or_link(entry)) {
                    diagnostics.push_back(
                        std::string("invalid locked JIT cache entry: ")
                        + error.what());
                    quarantine =
                        quarantine_invalid_entry(entry, root, diagnostics);
                }
            }
        }

        // jit.py:1951-1964 — a racing publisher may have fixed the entry.
        try {
            PrepareResult cached = result_from_entry(
                "cached", cache_key, entry, inputs, diagnostics);
            if (quarantine) {
                remove_path(*quarantine);
                fsync_directory(quarantine->parent_path());
            }
            return cached;
        } catch (const codegen::JitManifestError&) {
            if (exists_or_link(entry))
                throw codegen::JitManifestError(
                    "a conflicting JIT entry appeared before compilation");
        }

        // jit.py:1966-1976 — staging and source write.
        staging_directory =
            create_staging_directory(root / ".staging", cache_key);
        staging_released = false;
        // The engine publishes host standalone plugins; jit.py:1967-1973
        // admits exactly plugin.cpp/plugin.cu/module.cu/module.hip.
        static constexpr const char* kAllowedSourceNames[] = {
            "plugin.cpp", "plugin.cu", "module.cu", "module.hip"};
        const std::string source_name = request.source_name;
        if (std::find(
                std::begin(kAllowedSourceNames), std::end(kAllowedSourceNames),
                source_name)
            == std::end(kAllowedSourceNames))
            throw JitError("JIT compiler source name is unsupported");

        write_file(staging_directory / source_name, request.key_request.source);
        const std::string artifact_name =
            inputs.at("artifact").get_ref<const std::string&>();
        const std::filesystem::path artifact_path =
            staging_directory / artifact_name;

        // jit.py:2023-2038 — the in-process compile_source shape: the
        // caller-provided bytes are written, then size-checked.
        write_file(artifact_path, request.artifact_bytes);
        if (request.artifact_bytes.empty())
            throw JitError(
                request.compiler_label
                + " did not produce a non-empty artifact");
        fsync_path(artifact_path);

        // jit.py:2045-2063 — manifest, fsync ordering, staging validation.
        codegen::ManifestRequest manifest_request;
        manifest_request.key_inputs = inputs;
        manifest_request.cache_key = cache_key;
        manifest_request.publication_id = codegen::generate_publication_id();
        manifest_request.source_name = source_name;
        manifest_request.artifact_name = artifact_name;
        manifest_request.artifact_sha256 =
            codegen::sha256_hex(request.artifact_bytes);
        manifest_request.artifact_size =
            static_cast<long long>(request.artifact_bytes.size());
        manifest_request.compiler_command = request.compiler_command;
        manifest_request.compiler_options = request.compiler_options;
        const nlohmann::json manifest =
            codegen::build_manifest(manifest_request);

        // Python: _write_json — json.dump(indent=2, sort_keys=True) + "\n".
        write_file(
            staging_directory / "manifest.json",
            codegen::python_json_dumps(manifest, 2) + "\n");
        validated_entry(staging_directory, cache_key, inputs);
        fsync_directory(staging_directory);

        // jit._prepare_compiled_artifact's publication arm: an atomic
        // no-replace rename, with the explicit lock-fallback mode for
        // filesystems that cannot provide one. EEXIST means another process
        // published first.
        bool published = false;
        try {
            published =
                publish_directory_no_replace(staging_directory, entry);
        } catch (const JitPublicationUnsupported& error) {
            const std::string action = publication_action(
                publish_mode, error.lock_fallback_supported);
            if (action != "fallback") {
                if (action == "refuse-with-lock-fallback-hint")
                    throw JitPublicationUnsupported(
                        std::string(error.what())
                        + "; use a node-local cache or set "
                          "SYMMETRIX_JIT_PUBLISH=lock-fallback to opt into "
                          "non-atomic publication with a small cross-process "
                          "race window");
                throw;
            }
            diagnostics.push_back(
                std::string("non-atomic publication (lock-fallback): ")
                + error.what()
                + "; ordinary rename has a small cross-process race window");
            published = publish_directory_with_lock_file(
                staging_directory, entry, request.lock_timeout,
                request.stale_lock_age, diagnostics);
        }

        PrepareResult result;
        if (published) {
            staging_released = true;
            fsync_directory(entry.parent_path());
            result = result_from_entry(
                "built", cache_key, entry, inputs, diagnostics);
        } else {
            diagnostics.push_back(
                "another process published the JIT artifact first");
            result = result_from_entry(
                "cached", cache_key, entry, inputs, diagnostics);
        }

        // jit.py:2106-2108 — the finally arm removes an unpublished staging
        // directory (the loser of a publication race keeps nothing).
        if (!staging_released) {
            remove_path(staging_directory);
            staging_directory.clear();
        }

        // jit.py:2090-2092 — a successful publication supersedes the
        // quarantined evidence.
        if (quarantine) {
            remove_path(*quarantine);
            fsync_directory(quarantine->parent_path());
        }
        return result;
    } catch (...) {
        // jit.py:2094-2105 — every failure becomes a fallback result with
        // "<TypeName>: <message>" diagnostics.
        diagnostics.push_back(python_exception_text());
        PrepareResult fallback;
        fallback.status = "fallback";
        fallback.cache_key = cache_key;
        fallback.diagnostics = std::move(diagnostics);
        fallback.reason = python_exception_message();
        if (!staging_directory.empty() && !staging_released)
            remove_path(staging_directory);
        return fallback;
    }
}

// ---------------------------------------------------------------------------
// source_cache_probe / source_cache_prepare — the source-keyed stage path
// ---------------------------------------------------------------------------

bool has_legacy_source_cache_root(const std::string& target)
{
    // A legacy root holds per-target manifests for every admitted target;
    // `require_manifest_target` rejects a foreign manifest downstream.
    return target == "host" || stageidentity::is_cuda_target(target);
}

std::optional<SourcePrepareResult> source_cache_probe(
    const std::filesystem::path& cache_root, const std::string& source,
    double lock_timeout, double stale_lock_age,
    std::optional<long long> expected_generation_version,
    const std::string& expected_target)
{
    std::vector<std::string> diagnostics;
    stageidentity::SourceIdentity identity;
    std::filesystem::path entry;
    try {
        if (lock_timeout < 0)
            throw std::invalid_argument("lock_timeout must be nonnegative");
        if (stale_lock_age <= 0)
            throw std::invalid_argument("stale_lock_age must be positive");
        require_generation(expected_generation_version);
        identity = stageidentity::source_identity(source);
        const std::filesystem::path root = expected_target.empty()
            ? cache_root : cache_root / "targets" / expected_target;
        entry = root / "artifacts" / identity.stage_key;
        ensure_reusable_cache_root(root);
        return source_result_from_entry(
            "cached", identity, entry, diagnostics, expected_target);
    } catch (const codegen::JitManifestError&) {
        if (has_legacy_source_cache_root(expected_target)
            && !exists_or_link(entry)) {
            const std::filesystem::path legacy_entry =
                cache_root / "artifacts" / identity.stage_key;
            try {
                return source_result_from_entry(
                    "cached", identity, legacy_entry, diagnostics, expected_target);
            } catch (const codegen::JitManifestError&) {
            }
        }
        return std::nullopt;
    }
}

std::optional<SourcePrepareResult> installed_cache_probe(
    const std::filesystem::path& root, const std::string& stage_key,
    bool require_source, const std::string& expected_target)
{
    const auto digest_text = [](const std::string& text) {
        return text.size() == 64
            && std::all_of(
                text.begin(), text.end(), [](unsigned char byte) {
                    return (byte >= '0' && byte <= '9')
                        || (byte >= 'a' && byte <= 'f');
                });
    };
    if (!digest_text(stage_key))
        return std::nullopt;
    const std::filesystem::path entry = root / stage_key;
    std::error_code error;
    if (std::filesystem::is_symlink(entry, error)
        || !std::filesystem::is_directory(entry, error) || error)
        return std::nullopt;
    if (require_source) {
        try {
            const stageidentity::LocalEntry local =
                stageidentity::validate_local_entry(
                    entry, stage_key, expected_target);
            SourcePrepareResult result;
            result.status = "cached";
            result.identity = local.identity;
            result.entry_path = entry;
            result.artifact_path = local.artifact_path;
            result.manifest_path = local.manifest_path;
            result.manifest = local.manifest;
            return result;
        } catch (const codegen::JitManifestError&) {
            return std::nullopt;
        }
    }

    // Installed package entry: artifact + per-stage manifest only. The
    // recorded source identity is trusted release provenance; location,
    // manifest structure, and artifact size/digest are still verified.
    stageidentity::InstalledEntry installed;
    try {
        installed = stageidentity::validate_installed_entry(
            entry, stage_key, expected_target);
    } catch (const codegen::JitManifestError&) {
        return std::nullopt;
    }
    SourcePrepareResult result;
    result.status = "cached";
    result.source_free = true;
    result.identity = installed.identity;
    result.entry_path = entry;
    result.artifact_path = installed.artifact_path;
    result.manifest_path = installed.manifest_path;
    result.manifest = std::move(installed.manifest);
    return result;
}

SourcePrepareResult source_cache_prepare(const SourcePrepareRequest& request)
{
    std::vector<std::string> diagnostics;
    stageidentity::SourceIdentity identity;
    std::filesystem::path staging_directory;
    bool staging_released = false;

    try {
        assert(
            std::string_view(std::setlocale(LC_NUMERIC, nullptr)) == "C"
            && "LC_NUMERIC must stay C for byte-identical JIT cache digests");

        if (request.lock_timeout < 0)
            throw std::invalid_argument("lock_timeout must be nonnegative");
        if (request.stale_lock_age <= 0)
            throw std::invalid_argument("stale_lock_age must be positive");
        const std::string publish_mode = publication_mode();
        require_generation(request.expected_generation_version);

        static constexpr const char* kAllowedSourceNames[] = {
            "plugin.cpp", "plugin.cu", "module.cu", "module.hip"};
        if (std::find(
                std::begin(kAllowedSourceNames), std::end(kAllowedSourceNames),
                request.source_name)
            == std::end(kAllowedSourceNames))
            throw JitError("JIT compiler source name is unsupported");
        if (!request.provenance.is_object())
            throw std::invalid_argument(
                "source provenance must be a JSON object");
        std::string target;
        if (request.provenance.contains("target")) {
            if (!request.provenance.at("target").is_string())
                throw std::invalid_argument(
                    "source provenance target must be a string");
            target = request.provenance.at("target").get<std::string>();
            if (!stageidentity::is_supported_target(target))
                throw std::invalid_argument(
                    "unsupported source provenance target '" + target + "'");
        }

        identity = stageidentity::source_identity(request.source);
        const std::filesystem::path root = target.empty()
            ? request.cache_root : request.cache_root / "targets" / target;
        const std::filesystem::path entry =
            root / "artifacts" / identity.stage_key;
        const std::filesystem::path lock_path =
            root / "locks" / (identity.stage_key + ".lock");

        ensure_reusable_cache_root(root);
        try {
            return source_result_from_entry(
                "cached", identity, entry, diagnostics, target);
        } catch (const codegen::JitManifestError& error) {
            if (exists_or_link(entry))
                diagnostics.push_back(
                    std::string("invalid cached JIT entry: ") + error.what());
        }
        if (has_legacy_source_cache_root(target) && !exists_or_link(entry)) {
            const std::filesystem::path legacy_entry =
                request.cache_root / "artifacts" / identity.stage_key;
            try {
                return source_result_from_entry(
                    "cached", identity, legacy_entry, diagnostics, target);
            } catch (const codegen::JitManifestError& error) {
                if (exists_or_link(legacy_entry))
                    diagnostics.push_back(
                        std::string("invalid legacy cached JIT entry: ")
                        + error.what());
            }
        }

        ensure_cache_root(root, false);
        mkdir_private(root / "artifacts");
        mkdir_private(root / ".staging");
        remove_abandoned_staging_directories(
            root, identity.stage_key, diagnostics);

        std::optional<std::filesystem::path> quarantine;
        if (exists_or_link(entry)) {
            const auto lock = ScopedKeyLock::acquire(
                lock_path, request.lock_timeout, request.stale_lock_age,
                diagnostics);
            try {
                return source_result_from_entry(
                    "cached", identity, entry, diagnostics, target);
            } catch (const codegen::JitManifestError& error) {
                if (exists_or_link(entry)) {
                    diagnostics.push_back(
                        std::string("invalid locked JIT cache entry: ")
                        + error.what());
                    quarantine =
                        quarantine_invalid_entry(entry, root, diagnostics);
                }
            }
        }

        try {
            SourcePrepareResult cached = source_result_from_entry(
                "cached", identity, entry, diagnostics, target);
            if (quarantine) {
                remove_path(*quarantine);
                fsync_directory(quarantine->parent_path());
            }
            return cached;
        } catch (const codegen::JitManifestError&) {
            if (exists_or_link(entry))
                throw codegen::JitManifestError(
                    "a conflicting JIT entry appeared before compilation");
        }

        staging_directory =
            create_staging_directory(root / ".staging", identity.stage_key);
        staging_released = false;
        write_file(staging_directory / request.source_name, request.source);
        const std::string artifact_name = request.artifact_suffix.empty()
            ? codegen::artifact_filename(request.artifact_name)
            : codegen::artifact_filename(
                  request.artifact_name, request.artifact_suffix);
        const std::filesystem::path artifact_path =
            staging_directory / artifact_name;
        write_file(artifact_path, request.artifact_bytes);
        if (request.artifact_bytes.empty())
            throw JitError(
                request.compiler_label
                + " did not produce a non-empty artifact");
        fsync_path(artifact_path);

        std::string access_sha256;
        if (request.provenance.contains("access_sha256")) {
            const auto& value = request.provenance.at("access_sha256");
            if (!value.is_string())
                throw std::invalid_argument(
                    "source provenance access_sha256 must be a string");
            access_sha256 = value.get<std::string>();
        }
        const nlohmann::json manifest = stageidentity::build_source_manifest(
            identity, request.source_name, artifact_name,
            codegen::sha256_hex(request.artifact_bytes),
            static_cast<std::uint64_t>(request.artifact_bytes.size()),
            request.compiler_command, request.compiler_options,
            request.provenance, access_sha256);
        write_file(
            staging_directory / std::string(
                stageidentity::source_manifest_filename),
            codegen::python_json_dumps(manifest, 2) + "\n");
        stageidentity::validate_local_entry_contents(
            staging_directory, identity.stage_key, target);
        fsync_directory(staging_directory);

        bool published = false;
        try {
            published =
                publish_directory_no_replace(staging_directory, entry);
        } catch (const JitPublicationUnsupported& error) {
            const std::string action = publication_action(
                publish_mode, error.lock_fallback_supported);
            if (action != "fallback") {
                if (action == "refuse-with-lock-fallback-hint")
                    throw JitPublicationUnsupported(
                        std::string(error.what())
                        + "; use a node-local cache or set "
                          "SYMMETRIX_JIT_PUBLISH=lock-fallback to opt into "
                          "non-atomic publication with a small cross-process "
                          "race window");
                throw;
            }
            diagnostics.push_back(
                std::string("non-atomic publication (lock-fallback): ")
                + error.what()
                + "; ordinary rename has a small cross-process race window");
            published = publish_directory_with_lock_file(
                staging_directory, entry, request.lock_timeout,
                request.stale_lock_age, diagnostics);
        }

        SourcePrepareResult result;
        if (published) {
            staging_released = true;
            fsync_directory(entry.parent_path());
            result = source_result_from_entry(
                "built", identity, entry, diagnostics, target);
        } else {
            diagnostics.push_back(
                "another process published the JIT artifact first");
            result = source_result_from_entry(
                "cached", identity, entry, diagnostics, target);
        }

        if (!staging_released) {
            remove_path(staging_directory);
            staging_directory.clear();
        }
        if (quarantine) {
            remove_path(*quarantine);
            fsync_directory(quarantine->parent_path());
        }
        return result;
    } catch (...) {
        diagnostics.push_back(python_exception_text());
        SourcePrepareResult fallback;
        fallback.status = "fallback";
        fallback.identity = identity;
        fallback.diagnostics = std::move(diagnostics);
        fallback.reason = python_exception_message();
        if (!staging_directory.empty() && !staging_released)
            remove_path(staging_directory);
        return fallback;
    }
}

// ---------------------------------------------------------------------------
// stage_cache_quarantine — the jit.py:1787-1844 orchestration
// ---------------------------------------------------------------------------

QuarantineResult stage_cache_quarantine(
    const std::filesystem::path& cache_root, const std::string& cache_key,
    const nlohmann::json& expected_manifest, const std::string& reason,
    double lock_timeout, double stale_lock_age)
{
    const std::filesystem::path entry = cache_root / "artifacts" / cache_key;
    const std::filesystem::path lock_path =
        cache_root / "locks" / (cache_key + ".lock");
    std::vector<std::string> diagnostics = {
        "artifact load validation failed: " + reason,
    };
    const nlohmann::json expected_inputs = expected_manifest.at("key_inputs");

    ensure_cache_root(cache_root, true);
    QuarantineResult result;
    {
        const auto lock = ScopedKeyLock::acquire(
            lock_path, lock_timeout, stale_lock_age, diagnostics);
        std::optional<std::filesystem::path> quarantine;
        if (!exists_or_link(entry)) {
            diagnostics.push_back("JIT cache entry was already absent");
        } else {
            try {
                const nlohmann::json current = codegen::validate_manifest(
                    entry, cache_key, expected_inputs);
                if (!python_json_equal(current, expected_manifest)) {
                    diagnostics.push_back(
                        "skipped quarantine because the cache key has a "
                        "newer publication");
                    result.diagnostics = std::move(diagnostics);
                    return result;
                }
            } catch (const codegen::JitManifestError& error) {
                diagnostics.push_back(
                    std::string(
                        "current JIT cache entry is invalid and will be "
                        "quarantined: ")
                    + error.what());
            }
            quarantine =
                quarantine_invalid_entry(entry, cache_root, diagnostics);
        }
        if (quarantine) {
            // jit.py:1836-1843 — supersede older quarantines of this key.
            const std::string prefix = entry.filename().string() + "-";
            std::error_code error;
            for (const auto& item :
                 std::filesystem::directory_iterator(
                     quarantine->parent_path(), error)) {
                const std::filesystem::path previous = item.path();
                if (previous == *quarantine)
                    continue;
                if (previous.filename().string().compare(
                        0, prefix.size(), prefix)
                    != 0)
                    continue;
                remove_path(previous);
                diagnostics.push_back(
                    "removed superseded JIT quarantine at "
                    + previous.string());
            }
        }
        result.quarantine_path = quarantine;
    }
    result.diagnostics = std::move(diagnostics);
    return result;
}

// ---------------------------------------------------------------------------
// stage_cache_lock_probe — test seam
// ---------------------------------------------------------------------------

LockProbeResult stage_cache_lock_probe(
    const std::filesystem::path& cache_root, const std::string& cache_key,
    double timeout, double stale_lock_age, double hold_seconds)
{
    LockProbeResult result;
    const std::filesystem::path lock_path =
        cache_root / "locks" / (cache_key + ".lock");
    try {
        const auto lock = ScopedKeyLock::acquire(
            lock_path, timeout, stale_lock_age, result.diagnostics);
        result.acquired = true;
        if (hold_seconds > 0.0)
            std::this_thread::sleep_for(
                std::chrono::duration<double>(hold_seconds));
    } catch (...) {
        result.error = python_exception_text();
    }
    return result;
}

} // namespace symmetrix::stagecache

#else

namespace symmetrix::stagecache {

PrepareResult stage_cache_prepare(const PrepareRequest& request)
{
    PrepareResult result;
    result.status = "fallback";
    result.diagnostics.push_back(
        "JitError: the native JIT cache requires a POSIX platform");
    result.reason = std::string("the native JIT cache requires a POSIX platform");
    result.cache_key.clear();
    (void)request;
    return result;
}

std::optional<PrepareResult> stage_cache_probe(const PrepareRequest&)
{
    return std::nullopt;
}

SourcePrepareResult source_cache_prepare(const SourcePrepareRequest& request)
{
    SourcePrepareResult result;
    result.status = "fallback";
    result.diagnostics.push_back(
        "JitError: the native JIT cache requires a POSIX platform");
    result.reason = std::string("the native JIT cache requires a POSIX platform");
    try {
        result.identity = stageidentity::source_identity(request.source);
    } catch (...) {
    }
    return result;
}

std::optional<SourcePrepareResult> source_cache_probe(
    const std::filesystem::path&, const std::string&, double, double,
    std::optional<long long>, const std::string&)
{
    return std::nullopt;
}

std::optional<SourcePrepareResult> installed_cache_probe(
    const std::filesystem::path&, const std::string&, bool, const std::string&)
{
    return std::nullopt;
}

QuarantineResult stage_cache_quarantine(
    const std::filesystem::path&, const std::string&, const nlohmann::json&,
    const std::string&, double, double)
{
    QuarantineResult result;
    result.diagnostics.push_back(
        "JitError: the native JIT cache requires a POSIX platform");
    return result;
}

LockProbeResult stage_cache_lock_probe(
    const std::filesystem::path&, const std::string&, double, double, double)
{
    LockProbeResult result;
    result.error = "JitError: the native JIT cache requires a POSIX platform";
    return result;
}

RenameFailureReport rename_failure_report(int)
{
    RenameFailureReport report;
    report.kind = "unsupported-permanent";
    report.message = "atomic no-replace JIT publication requires Linux or macOS";
    return report;
}

std::string publication_action(const std::string&, bool)
{
    return "refuse";
}

} // namespace symmetrix::stagecache

#endif
