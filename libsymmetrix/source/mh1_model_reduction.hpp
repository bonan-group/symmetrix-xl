#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

// The load-time fold (M2.4 Task 4): `1/(alpha + beta*rho)` is the exact
// identity `(1/alpha) * 1/(1 + (beta/alpha)*rho)`, so every `linear_1` weight
// is scaled by `1/alpha` and each layer carries one derived scalar,
// `h<layer>.density_scale = beta/alpha`. The residual is added after the
// divide, so no other linear is scaled.
struct Mh1ReducedModel {
    std::map<std::string, std::vector<double>> arrays;
    std::uint64_t source_sha;
};

Mh1ReducedModel reduce_mh1_model(const nlohmann::json& model);
