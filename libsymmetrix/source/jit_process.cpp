#include "jit_process.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)

// The native prepare path spawns host compilers with posix_spawn and probes
// the POSIX process table; neither exists on Windows. jit.py already refuses
// standalone Execution JIT builds there ("standalone Execution JIT builds are
// not supported on Windows"), so these entry points report the unsupported
// platform instead of pretending to run a child.
namespace symmetrix::process {

char** current_environment()
{
    return nullptr;
}

RunResult run(const RunRequest&)
{
    RunResult result;
    result.error = "child processes are unsupported on this platform";
    return result;
}

std::optional<std::string> which(const std::string&)
{
    return std::nullopt;
}

} // namespace symmetrix::process

#else

#include <cerrno>
#include <chrono>
#include <thread>

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#else
extern char** environ;
#endif

namespace symmetrix::process {

char** current_environment()
{
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return ::environ;
#endif
}

namespace {

struct TempDescriptor {
    int fd = -1;
    ~TempDescriptor()
    {
        if (fd >= 0)
            ::close(fd);
    }
};

// Anonymous scratch file: mkstemp in TMPDIR, then unlink so the child's
// output never occupies a visible path (the caller reads through the kept
// descriptor). The template must be mutable and NUL-terminated.
int scratch_descriptor()
{
    const char* directory = std::getenv("TMPDIR");
    std::string path =
        std::string(directory != nullptr && *directory != '\0' ? directory
                                                               : "/tmp")
        + "/symmetrix-jit-XXXXXX";
    std::vector<char> buffer(path.begin(), path.end());
    buffer.push_back('\0');
    const int fd = ::mkstemp(buffer.data());
    if (fd < 0)
        throw std::runtime_error(
            "could not create a compiler scratch file: "
            + std::string(std::strerror(errno)));
    ::unlink(buffer.data());
    return fd;
}

std::string read_descriptor(int fd)
{
    ::lseek(fd, 0, SEEK_SET);
    std::string text;
    char chunk[8192];
    while (true) {
        const ssize_t count = ::read(fd, chunk, sizeof(chunk));
        if (count < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if (count == 0)
            break;
        text.append(chunk, static_cast<std::size_t>(count));
    }
    return text;
}

void write_descriptor(int fd, const std::string& text)
{
    std::size_t written = 0;
    while (written < text.size()) {
        const ssize_t count = ::write(
            fd, text.data() + written, text.size() - written);
        if (count < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error(
                "could not feed compiler stdin: "
                + std::string(std::strerror(errno)));
        }
        written += static_cast<std::size_t>(count);
    }
    ::lseek(fd, 0, SEEK_SET);
}

char** environment_pointer(
    std::vector<std::string>& storage, std::vector<char*>& pointers)
{
    pointers.reserve(storage.size() + 1);
    for (auto& entry : storage)
        pointers.push_back(entry.data());
    pointers.push_back(nullptr);
    return pointers.data();
}

} // namespace

RunResult run(const RunRequest& request)
{
    RunResult result;
    if (request.command.empty()) {
        result.error = "argument vector must not be empty";
        return result;
    }

    TempDescriptor out_file;
    TempDescriptor err_file;
    TempDescriptor in_file;
    out_file.fd = scratch_descriptor();
    err_file.fd = scratch_descriptor();
    if (request.stdin_text.has_value()) {
        in_file.fd = scratch_descriptor();
        write_descriptor(in_file.fd, *request.stdin_text);
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, out_file.fd, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err_file.fd, STDERR_FILENO);
    if (request.stdin_text.has_value())
        posix_spawn_file_actions_adddup2(&actions, in_file.fd, STDIN_FILENO);
    else
        posix_spawn_file_actions_addopen(
            &actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);

    std::vector<char*> argv;
    argv.reserve(request.command.size() + 1);
    for (const auto& argument : request.command)
        argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);

    std::vector<std::string> environment_storage;
    std::vector<char*> environment_pointers;
    char** environment = current_environment();
    if (request.environment.has_value()) {
        environment_storage = *request.environment;
        environment =
            environment_pointer(environment_storage, environment_pointers);
    }

    pid_t child = -1;
    // posix_spawnp performs the PATH search subprocess.run's list form does;
    // posix_spawn would reject a bare name like "c++" with ENOENT.
    const int spawned = ::posix_spawnp(
        &child, argv.front(), &actions, nullptr, argv.data(), environment);
    posix_spawn_file_actions_destroy(&actions);
    if (spawned != 0) {
        result.error = std::string(std::strerror(spawned));
        return result;
    }
    result.started = true;

    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(request.timeout));
    int status = 0;
    while (true) {
        const pid_t reaped = ::waitpid(child, &status, WNOHANG);
        if (reaped == child)
            break;
        if (reaped < 0) {
            if (errno == EINTR)
                continue;
            result.error = std::string(std::strerror(errno));
            result.started = false;
            result.stdout_text = read_descriptor(out_file.fd);
            result.stderr_text = read_descriptor(err_file.fd);
            return result;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            ::kill(child, SIGKILL);
            while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
            }
            result.timed_out = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    result.stdout_text = read_descriptor(out_file.fd);
    result.stderr_text = read_descriptor(err_file.fd);
    if (!result.timed_out)
        result.exit_status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return result;
}

std::optional<std::string> which(const std::string& executable)
{
    if (executable.empty())
        return std::nullopt;
    const auto usable = [](const std::string& candidate) {
        struct stat metadata;
        if (::stat(candidate.c_str(), &metadata) != 0)
            return false;
        return S_ISREG(metadata.st_mode) && ::access(candidate.c_str(), X_OK) == 0;
    };
    if (executable.find('/') != std::string::npos)
        return usable(executable) ? std::optional<std::string>(executable)
                                  : std::nullopt;
    const char* raw_path = std::getenv("PATH");
    const std::string path = raw_path == nullptr ? std::string() : raw_path;
    std::size_t begin = 0;
    while (begin <= path.size()) {
        const std::size_t end = path.find(':', begin);
        const std::size_t stop = end == std::string::npos ? path.size() : end;
        const std::string directory = path.substr(begin, stop - begin);
        const std::string candidate =
            (directory.empty() ? std::string(".") : directory) + "/"
            + executable;
        if (usable(candidate))
            return candidate;
        if (end == std::string::npos)
            break;
        begin = end + 1;
    }
    return std::nullopt;
}

} // namespace symmetrix::process

#endif

namespace symmetrix::process {

std::vector<std::string> shell_split(const std::string& text)
{
    std::vector<std::string> tokens;
    std::string current;
    bool token_open = false;
    const auto is_space = [](char character) {
        return character == ' ' || character == '\t' || character == '\n'
            || character == '\r' || character == '\v' || character == '\f';
    };
    std::size_t index = 0;
    while (index < text.size()) {
        const char character = text[index];
        if (is_space(character)) {
            if (token_open) {
                tokens.push_back(current);
                current.clear();
                token_open = false;
            }
            ++index;
            continue;
        }
        token_open = true;
        if (character == '\\') {
            ++index;
            if (index >= text.size())
                throw std::invalid_argument("No escaped character");
            current.push_back(text[index]);
            ++index;
            continue;
        }
        if (character == '\'') {
            ++index;
            while (index < text.size() && text[index] != '\'')
                current.push_back(text[index++]);
            if (index >= text.size())
                throw std::invalid_argument("No closing quotation");
            ++index;
            continue;
        }
        if (character == '"') {
            ++index;
            bool closed = false;
            while (index < text.size()) {
                const char inner = text[index];
                if (inner == '"') {
                    closed = true;
                    ++index;
                    break;
                }
                if (inner == '\\' && index + 1 < text.size()) {
                    const char escaped = text[index + 1];
                    if (escaped == '"' || escaped == '\\') {
                        current.push_back(escaped);
                        index += 2;
                        continue;
                    }
                    current.push_back('\\');
                    ++index;
                    continue;
                }
                current.push_back(inner);
                ++index;
            }
            if (!closed)
                throw std::invalid_argument("No closing quotation");
            continue;
        }
        current.push_back(character);
        ++index;
    }
    if (token_open)
        tokens.push_back(current);
    return tokens;
}

} // namespace symmetrix::process
