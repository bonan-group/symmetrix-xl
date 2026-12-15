#ifndef SYMMETRIX_MACE_KOKKOS_EDGE_GEOMETRY_SHIFT_HPP
#define SYMMETRIX_MACE_KOKKOS_EDGE_GEOMETRY_SHIFT_HPP

#include <Kokkos_Core.hpp>

namespace symmetrix::execution {

// One Cartesian component of an edge's reference displacement, rebuilt from
// the two reference positions and the edge's integer lattice shift. Both the
// whole-module tiled geometry and the tiled walk read edges through this
// formula, so a prepared graph keeps shift codes instead of edge vectors.
template <typename Positions, typename Shifts, typename Cell>
KOKKOS_INLINE_FUNCTION double shift_reference_component(
    const Positions& reference_positions, const Shifts& shifts, const Cell& cell,
    int source, int node, int shift_offset, int component)
{
    double reference = reference_positions(3*source+component)
        -reference_positions(3*node+component);
    for (int lattice=0; lattice<3; ++lattice)
        reference += static_cast<double>(shifts(shift_offset+lattice))
            *cell(3*lattice+component);
    return reference;
}

} // namespace symmetrix::execution

#endif
