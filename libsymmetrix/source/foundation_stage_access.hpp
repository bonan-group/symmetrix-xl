#pragma once

// Kokkos-free foundation-stage access contract parsing.
//
// The runtime bundle loader and the native MH0 stage registry both admit the
// same canonical per-stage access JSON. Keeping the parser here keeps the
// registry translation unit free of Kokkos while preserving one validation
// rule.

#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace symmetrix::foundation_pipeline {

struct FoundationStageAccessEntry {
    std::string kind;
    std::vector<std::string> aliases;
    bool atomic = false;
    bool nonzero = false;
};

// Parses and validates the canonical per-stage access JSON. Throws
// std::invalid_argument for malformed content.
inline std::map<std::string, FoundationStageAccessEntry> parse_stage_access(
    const nlohmann::json& access_json)
{
    if (!access_json.is_object() || access_json.empty())
        throw std::invalid_argument(
            "Foundation stage access declaration is invalid.");
    static const std::set<std::string> kinds = {
        "read_only", "overwrite", "read_modify_write", "unused"};
    std::map<std::string, FoundationStageAccessEntry> table;
    for (auto it = access_json.begin(); it != access_json.end(); ++it) {
        const auto& value = it.value();
        FoundationStageAccessEntry entry;
        if (!value.is_object() || !value.contains("kind")
            || !value.at("kind").is_string()
            || !kinds.contains(value.at("kind").get<std::string>()))
            throw std::invalid_argument(
                "Foundation stage access entry for '" + it.key()
                + " has an invalid kind.");
        entry.kind = value.at("kind").get<std::string>();
        if (value.contains("aliases")) {
            if (!value.at("aliases").is_array())
                throw std::invalid_argument(
                    "Foundation stage access aliases for '" + it.key()
                    + " are invalid.");
            for (const auto& alias : value.at("aliases")) {
                if (!alias.is_string())
                    throw std::invalid_argument(
                        "Foundation stage access aliases for '" + it.key()
                        + " are invalid.");
                entry.aliases.push_back(alias.get<std::string>());
            }
        }
        if (value.contains("atomic")
            && !value.at("atomic").is_boolean())
            throw std::invalid_argument(
                "Foundation stage access atomic flag for '" + it.key()
                + " is invalid.");
        if (value.contains("nonzero")
            && !value.at("nonzero").is_boolean())
            throw std::invalid_argument(
                "Foundation stage access nonzero flag for '" + it.key()
                + " is invalid.");
        entry.atomic = value.value("atomic", false);
        entry.nonzero = value.value("nonzero", false);
        table.emplace(it.key(), std::move(entry));
    }
    return table;
}

} // namespace symmetrix::foundation_pipeline
