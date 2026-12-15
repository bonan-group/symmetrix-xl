#pragma once

namespace symmetrix::standard_r0 {

// R0 coefficients are materialized for ordered receiver/neighbor pairs.
constexpr int ordered_pair_id(
    const int receiver_type,
    const int neighbor_type,
    const int active_type_count)
{
    return receiver_type*active_type_count+neighbor_type;
}

} // namespace symmetrix::standard_r0
