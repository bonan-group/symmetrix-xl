#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

// Family-neutral execution mode.  Symmetrix serves one prepared ``direct``
// execution route; the retired ``materialized`` and ``generic`` routes are
// rejected by the parser below.  The mode strings are the cross-language
// contract with the Python calculators, so every accepted spelling, error
// text, and canonical name below is fixed by that interface rather than by
// this header's naming.
enum class ExecutionMode {
    direct,
};

inline ExecutionMode parse_execution_mode(std::string_view mode)
{
    if (mode == "direct" || mode == "factorized" || mode == "direct_streamed")
        return ExecutionMode::direct;
    throw std::invalid_argument(
        "streamed_edges='direct' is the only supported execution mode "
        "(compatibility aliases: 'factorized', 'direct_streamed'); the retired "
        "routes have no in-tree implementation, so compare against the "
        "upstream reference package instead.");
}

inline std::string execution_mode_name(ExecutionMode mode)
{
    switch (mode) {
    case ExecutionMode::direct:
        return "direct";
    }
    throw std::logic_error("Invalid streamed-edge mode.");
}

constexpr bool uses_prepared_execution(const ExecutionMode mode)
{
    return mode == ExecutionMode::direct;
}

constexpr bool uses_direct_execution(const ExecutionMode mode)
{
    return mode == ExecutionMode::direct;
}

constexpr bool admits_low_memory(const ExecutionMode mode)
{
    return uses_direct_execution(mode);
}
