#pragma once

#include <string>
#include <vector>

#include "nlohmann/json.hpp"

enum class MACEModelKind { mace, mace_field, mace_les };

struct SelectedMACEModel {
    nlohmann::json data;
    std::string selected_head;
    std::vector<std::string> available_heads;
    MACEModelKind kind = MACEModelKind::mace;
    double json_parse_ms = 0.0;
};

// Pair-spline (format-1) radial tables are retired.  Refuse every non-compact
// radial representation with the re-export remedy, before any head selection
// or model-type validation, so an old checkpoint gets that message rather than
// a later schema error.
void require_compact_radial(const nlohmann::json& data);

SelectedMACEModel read_selected_mace_model(
    const std::string& filename,
    const std::string& requested_head);
