#pragma once

#include <cstddef>
#include <type_traits>

#include "Kokkos_Core.hpp"

#include "foundation_pipeline_layout.hpp"

namespace symmetrix::mace_h1 {

// Node-major H1 buffer index. `H1(node, lm, channel)` of a
// Kokkos::View<Scalar***, Kokkos::LayoutRight> whose trailing extents are the
// model's num_LM/channels, which every caller establishes before constructing
// the index; the element offset is then an affine function of the three
// indices.
template <typename Scalar>
struct H1NodeMajorIndex {
    Scalar* base;
    int num_LM;
    int channels;

    KOKKOS_INLINE_FUNCTION
    Scalar& operator()(const int node, const int lm, const int channel) const {
        return base[(static_cast<std::size_t>(node)*num_LM
                     + static_cast<std::size_t>(lm))*channels
                    + static_cast<std::size_t>(channel)];
    }
};

// Slab-major H1 buffer index over the staged angular layout: slab l holds
// logical_nodes*(2l+1)*channels elements, and within it row node*(2l+1)+m.
// Mirrors AngularSlabDescriptor::offset without its host-side bounds checks.
// The descriptor is held by value (32 bytes of scalars) so the index can be
// captured into a device functor; a pointer to a host descriptor would be
// dereferenced on the device. `operator()` therefore stays arithmetic-only:
// the descriptor's own offset()/slab_offset() call the throwing
// detail::require_* helpers and cannot compile into device code.
template <typename Scalar>
struct H1SlabIndex {
    // The by-value capture is only sound while the descriptor stays a POD.
    static_assert(std::is_trivially_copyable_v<
        symmetrix::foundation_pipeline::AngularSlabDescriptor>);
    Scalar* base;
    symmetrix::foundation_pipeline::AngularSlabDescriptor layout;

    KOKKOS_INLINE_FUNCTION
    Scalar& operator()(const int node, const int lm, const int channel) const {
        int l = 0;
        while ((l+1)*(l+1) <= lm)
            ++l;
        const std::size_t magnetic = static_cast<std::size_t>(2*l+1);
        const std::size_t row = static_cast<std::size_t>(node)*magnetic
            + static_cast<std::size_t>(lm - l*l);
        const std::size_t slab_offset = layout.logical_nodes
            * static_cast<std::size_t>(l)*static_cast<std::size_t>(l)
            * layout.channels;
        return base[slab_offset + row*layout.channels
                    + static_cast<std::size_t>(channel)];
    }
};

}  // namespace symmetrix::mace_h1
