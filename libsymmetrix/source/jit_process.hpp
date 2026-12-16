#pragma once

// POSIX subprocess runner for the native prepare path (M4 Task 7).
//
// Port target: the host compiler spawn in symmetrix.jit._prepare_compiled_artifact
// (jit.py:1985-2026: subprocess.run(command, capture_output=True, text=True,
// timeout=compile_timeout, env=configuration.environment)) and the probe
// spawns in jit.probe_compiler_identity / jit._probe_host_compiler_flags.
//
// Mechanism ruling (documented in task-7-report.md): spawn through
// posix_spawnp(3) (PATH search, like subprocess.run's list form) with
// stdout/stderr/stdin redirected to anonymous temp files,
// then wait with waitpid(WNOHANG) polling and SIGKILL on deadline. Chosen over
// fork+exec (no atfork hazards with the OpenMP/Kokkos runtimes the caller has
// already initialized) and over popen(3) (a shell would re-interpret the
// compiler arguments Python passes through verbatim). No shell is ever
// involved: the argument vector reaches exec unchanged, matching
// subprocess.run's list form.

#include <optional>
#include <string>
#include <vector>

namespace symmetrix::process {

struct RunRequest {
    // argv[0]-first argument vector; no shell interpretation.
    std::vector<std::string> command;
    // Text fed to the child's stdin (Python: subprocess.run(input=...)).
    std::optional<std::string> stdin_text;
    // Full environment replacement as "KEY=VALUE" entries. nullopt inherits
    // this process's environment (Python: env=None).
    std::optional<std::vector<std::string>> environment;
    // Wall-clock deadline in seconds; the child is SIGKILLed when it trips.
    double timeout = 10.0;
};

struct RunResult {
    // False when the child could not be started at all (exec/posix_spawn
    // failure); `error` then carries the errno text (Python: OSError).
    bool started = false;
    // True when the deadline tripped and the child was killed
    // (Python: subprocess.TimeoutExpired).
    bool timed_out = false;
    // Exit status for a child that ran to completion; -1 when the child was
    // killed by a signal (never happens on the timeout path).
    int exit_status = -1;
    std::string stdout_text;
    std::string stderr_text;
    std::string error;
};

// Run one child process to completion. Never throws for child-side failures;
// only an unrecoverable temp-file/pipe setup problem propagates.
RunResult run(const RunRequest& request);

// Borrow this process's null-terminated environment on POSIX.
char** current_environment();

// Python: shutil.which (PATH lookup; absolute/relative paths with a slash are
// resolved directly). Returns nullopt when no executable is found.
std::optional<std::string> which(const std::string& executable);

// Python: shlex.split for one POSIX shell-style argument string: whitespace
// separation with single/double quotes and backslash escapes. Throws
// std::invalid_argument with shlex's message shapes ("No closing quotation").
std::vector<std::string> shell_split(const std::string& text);

} // namespace symmetrix::process
