#pragma once

// MH1 pipeline interlude seams (M2 Task 2): the minimal callable seams
// extracted verbatim from the MH-1 whole-module monolith
// (`mace_nonlinear_kokkos_impl.tpp`) for the sequence slots that have no
// compiled stage artifact in this milestone.
//
// Every function here is a pure extraction: the monolith calls the seam in
// place of the inline block it came from, so the whole-module path executes
// these bodies byte-identically (same kernel names, same index arithmetic,
// same operation order, same capture semantics). The seams are therefore
// part of the oracle, not a re-implementation of it, and the qualification
// tests can exercise them directly against an independent NumPy reference.
//
// Extracted seams and their monolith anchors:
//
//   mh1_seam_embedding_attributes      "nonlinear attrs"        :3765-3770
//   mh1_seam_density_transform         "nonlinear density"      :5014-5019
//   mh1_seam_density_gather            "nonlinear density gather" :5020-5025
//   mh1_seam_node_program_normalization "nonlinear normalization" :5196-5204
//   mh1_seam_readout_accumulate        "sum readout"            :5227-5230
//
// Deliberately NOT extracted (they are stage-artifact targets, M3): the
// `node_embedding.evaluate` / `interaction.density.evaluate` /
// `gate.evaluate` / `readouts[].evaluate` GEMM calls, every scratch
// allocation (`ensure_view` / `ordered_kokkos_deep_copy`), and the generated
// node-program / graphwide / spline_r paths, which stay untouched.

#include <Kokkos_Core.hpp>
#include <cstddef>

namespace symmetrix::mh1_pipeline {

// One-hot node attributes and the product-element map, both derived from the
// node types through the model's element index. The caller owns `attrs`
// (zero-initialized, `num_nodes` x `model_num_elements`) and the product
// element vector; the monolith keeps its own `ensure_view` /
// `ordered_kokkos_deep_copy(attrs, 0)` lines around this call.
//
// The view parameters are deduced so a host-only caller can hand in unmanaged
// host views over external memory (the walk's forward composition does); the
// kernel body is unchanged from the extraction.
template <typename Precision, typename NodeTypesView,
    typename ModelIndicesView, typename AttributesView, typename ProductView>
void mh1_seam_embedding_attributes(
    const int num_nodes,
    NodeTypesView node_types,
    ModelIndicesView model_indices,
    AttributesView attrs,
    ProductView product_elements)
{
    auto local_attrs=attrs;
    auto indices=model_indices;
    auto elements=product_elements;
    Kokkos::parallel_for(
        "nonlinear attrs",num_nodes,KOKKOS_LAMBDA(int node) {
            const int element=indices(node_types(node));
            local_attrs(node,element)=Precision(1);
            elements(node)=element;
        });
}

// Per-edge density raw value and its tanh-square basis. The streamed variant
// inlines a spline-aware expression of its own and is intentionally not
// routed here (generated paths stay untouched).
template <typename Precision>
void mh1_seam_density_transform(
    const int edges,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> density_matrix,
    Kokkos::View<Precision*> density_raw,
    Kokkos::View<Precision*> density_base)
{
    auto local_density_raw=density_raw;
    auto local_density_base=density_base;
    auto local_density_matrix=density_matrix;
    Kokkos::parallel_for("nonlinear density",edges,
        KOKKOS_LAMBDA(int edge) {
            const Precision raw=local_density_matrix(edge,0);
            const Precision base=Kokkos::tanh(raw*raw);
            local_density_raw(edge)=raw;
            local_density_base(edge)=base;
        });
}

// Per-node density: the gather of the tanh-square edge basis over the node's
// edge span, weighted by the local cutoff unless the cutoff is folded into
// the embedding.
template <typename Precision>
void mh1_seam_density_gather(
    const int num_nodes,
    Kokkos::View<const int*> local_offsets,
    Kokkos::View<const Precision*> density_base,
    Kokkos::View<const Precision*> local_cutoffs,
    const bool embed_cutoff,
    Kokkos::View<Precision*> densities)
{
    auto local_density_base=density_base;
    auto local_cutoffs_view=local_cutoffs;
    auto local_densities=densities;
    auto offsets=local_offsets;
    Kokkos::parallel_for("nonlinear density gather",num_nodes,
        KOKKOS_LAMBDA(int node) {
            Precision value=Precision(0);
            for(int edge=offsets(node);edge<offsets(node+1);++edge)
                value+=local_density_base(edge)
                    *(embed_cutoff?Precision(1):local_cutoffs_view(edge));
            local_densities(node)=value;
        });
}

// Node-program normalization: linear-over-(alpha+beta*density) plus the
// residual branch, elementwise over the retained pre-gate width.
template <typename Precision>
void mh1_seam_node_program_normalization(
    Kokkos::View<const Precision**,Kokkos::LayoutRight> linear_value,
    Kokkos::View<const Precision**,Kokkos::LayoutRight> residual,
    Kokkos::View<const Precision*> densities,
    const Precision alpha,const Precision beta,
    Kokkos::View<Precision**,Kokkos::LayoutRight> pre_gate)
{
    auto local_pre_gate=pre_gate;
    auto local_linear_value=linear_value;
    auto local_residual=residual;
    auto local_densities=densities;
    Kokkos::parallel_for("nonlinear normalization",local_pre_gate.size(),
        KOKKOS_LAMBDA(std::size_t flat) {
            const std::size_t node=flat/local_pre_gate.extent(1);
            const int k=flat%local_pre_gate.extent(1);
            local_pre_gate(node,k)=local_linear_value(node,k)
                /(alpha+beta*local_densities(node))+local_residual(node,k);
        });
}

// Readout interlude accumulation: the per-layer readout contribution adds
// into the node energy accumulator. The accumulator is `double` at every
// evaluator precision while the contribution carries the model precision,
// so the seam is typed on both.
template <typename Precision, typename Accumulator>
void mh1_seam_readout_accumulate(
    const int num_nodes,
    Kokkos::View<const Precision*> contribution,
    Kokkos::View<Accumulator*> energies)
{
    auto local_contribution=contribution;
    auto local_energies=energies;
    Kokkos::parallel_for("sum readout",num_nodes,KOKKOS_LAMBDA(int node) {
        local_energies(node)+=local_contribution(node);
    });
}

} // namespace symmetrix::mh1_pipeline
