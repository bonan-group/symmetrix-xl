#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>

// TODO: remove some of these headers?
#include "KokkosBatched_Util.hpp"
#include "KokkosBlas.hpp"
#include "KokkosBatched_Gemm_Decl.hpp"
#include "KokkosBlas_tpl_spec.hpp"
#if defined(KOKKOS_ENABLE_HIP) \
    && defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <rocblas/rocblas.h>
#endif
#include "nlohmann/json.hpp"
#include "sphericart.hpp"
#include "sphericart_cuda.hpp"
#include "spherical_harmonic_device.hpp"

#include "tools_kokkos.hpp"
#include "mace_kokkos.hpp"
#include "device_backend.hpp"
#include "factorized_blas.hpp"

using Kokkos::ALL;
using Kokkos::LayoutRight;
using Kokkos::make_pair;
using Kokkos::MemoryUnmanaged;
using Kokkos::parallel_for;
using Kokkos::PerTeam;
using Kokkos::subview;
using Kokkos::TeamPolicy;
using Kokkos::TeamVectorRange;
using Kokkos::TeamVectorMDRange;
using Kokkos::View;
template <typename Precision>
void MACEKokkos<Precision>::reduce_node_forces(
    const int num_nodes,
    Kokkos::View<const int*> edge_receivers,
    Kokkos::View<const int*> edge_sources)
{
    if (num_nodes < 0 || edge_receivers.extent(0) != edge_sources.extent(0))
        throw std::invalid_argument("Atom-force reduction extents are inconsistent.");
    if (atom_forces.extent(0) != 3*static_cast<std::size_t>(num_nodes))
        Kokkos::realloc(atom_forces, 3*static_cast<std::size_t>(num_nodes));
    Kokkos::deep_copy(factorized_execution_space, atom_forces, 0.0);
    const auto reduced_forces = atom_forces;
    const auto directed_forces = node_forces;
    const int num_edges = static_cast<int>(edge_sources.extent(0));
#ifdef SYMMETRIX_ENABLE_METAL
    // Host fast path, compiled into the Metal build only.
    if constexpr (std::is_same_v<
            typename decltype(factorized_execution_space)::memory_space,
            Kokkos::HostSpace>) {
        // A single host worker owns every update, so the scatter needs no
        // atomics; double compare-and-swap loops dominate this pass otherwise.
        if (factorized_execution_space.concurrency() == 1) {
            Kokkos::parallel_for(
                "MACEKokkos::reduce_node_forces",
                Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                    factorized_execution_space, 0, 1),
                [=] (int) {
                    const std::size_t edges = static_cast<std::size_t>(num_edges);
                    for (std::size_t edge=0; edge<edges; ++edge) {
                        const std::size_t receiver =
                            static_cast<std::size_t>(edge_receivers(edge));
                        const std::size_t source =
                            static_cast<std::size_t>(edge_sources(edge));
                        for (std::size_t component=0; component<3; ++component) {
                            const double force = directed_forces(3*edge+component);
                            reduced_forces(3*source+component) += force;
                            reduced_forces(3*receiver+component) -= force;
                        }
                    }
                });
            compose_model_forces(num_nodes);
            return;
        }
    }
#endif
    Kokkos::parallel_for(
        "MACEKokkos::reduce_node_forces",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_edges),
        KOKKOS_LAMBDA (const int edge) {
            const int receiver = edge_receivers(edge);
            const int source = edge_sources(edge);
            for (int component=0; component<3; ++component) {
                const double force = directed_forces(3*edge+component);
                Kokkos::atomic_add(
                    &reduced_forces(3*source+component), force);
                Kokkos::atomic_add(
                    &reduced_forces(3*receiver+component), -force);
            }
        });
    compose_model_forces(num_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_forces(
    const std::uint64_t graph_generation)
{
    reduce_prepared_node_forces(graph_generation);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_stress(
    const double volume, const std::uint64_t graph_generation)
{
    reduce_prepared_stress(volume, graph_generation);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_prepared_node_forces(
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Atom-force reduction requires the current completed Execution R1 graph.");
    if (direct_foundation_pipeline_enabled) {
        reduce_foundation_pipeline_atom_forces(graph_generation);
        compose_model_forces(
            static_cast<int>(execution_prepared_node_types.extent(0)));
        return;
    }
    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active) {
        if (!single_layer_tiled_outputs_ready)
            throw std::logic_error(
                "Single-layer tiled atom forces are not ready.");
        compose_model_forces(
            static_cast<int>(execution_prepared_node_types.extent(0)));
        return;
    }
    reduce_node_forces(
        static_cast<int>(execution_prepared_node_types.extent(0)),
        execution_edge_receivers,
        execution_prepared_neigh_indices);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_atom_forces_window(
    const std::uint64_t graph_generation, const int row_begin,
    const int row_count, const int edge_base, const bool zero)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Atom-force reduction requires the current prepared Execution "
            "R1 graph.");
    validate_foundation_pipeline_active_stream(graph_generation, false);
    const std::size_t feature_rows = 3*static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes,
            static_cast<int>(execution_prepared_node_types.extent(0))));
    if (atom_forces.extent(0) != feature_rows)
        Kokkos::realloc(atom_forces, feature_rows);
    if (zero)
        Kokkos::deep_copy(factorized_execution_space, atom_forces, 0.0);
    const auto reduced_forces = atom_forces;
    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto receiver_features = execution_prepared_receiver_feature_indices;
    const auto receiver_offsets = foundation_pipeline_receiver_offsets;
    const auto neigh_indices = foundation_pipeline_active_neigh_indices;
    const auto compact_forces = foundation_pipeline_directed_forces;
    Kokkos::parallel_for(
        "MACEKokkos::reduce_foundation_pipeline_atom_forces_window",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, row_begin, row_begin+row_count),
        KOKKOS_LAMBDA (const int row) {
            // The row owns a receiver index; its force row is that
            // receiver's feature node. Every per-edge view is indexed by
            // the tile-local edge.
            const int receiver = receiver_features(row_to_node(row));
            double sum[3] = {0.0, 0.0, 0.0};
            const int begin = receiver_offsets(row)-edge_base;
            const int end = receiver_offsets(row+1)-edge_base;
            for (int edge=begin; edge<end; ++edge) {
                const int source = neigh_indices(edge);
                for (int component=0; component<3; ++component) {
                    const double force = static_cast<double>(
                        compact_forces(3*edge+component));
                    Kokkos::atomic_add(
                        &reduced_forces(3*source+component), force);
                    sum[component] += force;
                }
            }
            for (int component=0; component<3; ++component)
                Kokkos::atomic_add(
                    &reduced_forces(3*receiver+component), -sum[component]);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_atom_forces(
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Atom-force reduction requires the current completed Execution R1 graph.");
    validate_foundation_pipeline_active_stream(graph_generation, true);
    const int num_nodes =
        static_cast<int>(execution_prepared_node_types.extent(0));
    // Directed forces scatter to source rows, so the buffer spans every
    // feature node; ghost sources own rows beyond the receiver count.
    const std::size_t feature_rows = 3*static_cast<std::size_t>(
        std::max(execution_prepared_num_feature_nodes, num_nodes));
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            decltype(factorized_execution_space), Kokkos::Cuda>) {
        if (atom_forces.extent(0) != feature_rows)
            throw std::logic_error(
                "Foundation pipeline atom forces were not finalized.");
        return;
    }
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<
            decltype(factorized_execution_space), Kokkos::HIP>) {
        if (atom_forces.extent(0) != feature_rows)
            throw std::logic_error(
                "Foundation pipeline atom forces were not finalized.");
        return;
    }
#endif
    if (atom_forces.extent(0) != feature_rows)
        Kokkos::realloc(atom_forces, feature_rows);
    Kokkos::deep_copy(factorized_execution_space, atom_forces, 0.0);
    const auto reduced_forces = atom_forces;
    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto receiver_features = execution_prepared_receiver_feature_indices;
    const auto receiver_offsets = foundation_pipeline_receiver_offsets;
    const auto neigh_indices = foundation_pipeline_active_neigh_indices;
    const auto compact_forces = foundation_pipeline_directed_forces;
    // When a deterministic reverse variant is loaded, use single-writer
    // ordered accumulation per feature node over the sorted source-row index
    // (mirroring CUDA's foundation_pipeline_forces_ordered_kernel) so host
    // OpenMP runs are bitwise repeatable in both FP32 and FP64.
    if (foundation_pipeline_deterministic_variant_loaded()
        && foundation_pipeline_source_row_offsets.extent(0)
            > static_cast<std::size_t>(num_nodes)) {
        const int num_features = static_cast<int>(feature_rows/3);
        const auto node_to_row = foundation_pipeline_node_to_row;
        const auto source_row_offsets = foundation_pipeline_source_row_offsets;
        const auto source_row_edges = foundation_pipeline_source_row_edges;
        Kokkos::parallel_for(
            "MACEKokkos::reduce_foundation_pipeline_atom_forces_ordered",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, num_features),
            KOKKOS_LAMBDA (const int feature) {
                const int row = node_to_row(feature);
                double fx = 0.0;
                double fy = 0.0;
                double fz = 0.0;
                if (row >= 0) {
                    const int in_begin = source_row_offsets(row);
                    const int in_end = source_row_offsets(row+1);
                    for (int slot=in_begin; slot<in_end; ++slot) {
                        const int edge = source_row_edges(slot);
                        fx += static_cast<double>(compact_forces(3*edge));
                        fy += static_cast<double>(compact_forces(3*edge+1));
                        fz += static_cast<double>(compact_forces(3*edge+2));
                    }
                    const int out_begin = receiver_offsets(row);
                    const int out_end = receiver_offsets(row+1);
                    for (int edge=out_begin; edge<out_end; ++edge) {
                        fx -= static_cast<double>(compact_forces(3*edge));
                        fy -= static_cast<double>(compact_forces(3*edge+1));
                        fz -= static_cast<double>(compact_forces(3*edge+2));
                    }
                } else {
                    const int edges = receiver_offsets(num_nodes);
                    for (int edge=0; edge<edges; ++edge) {
                        if (neigh_indices(edge) == feature) {
                            fx += static_cast<double>(compact_forces(3*edge));
                            fy += static_cast<double>(compact_forces(3*edge+1));
                            fz += static_cast<double>(compact_forces(3*edge+2));
                        }
                    }
                }
                reduced_forces(3*feature) = fx;
                reduced_forces(3*feature+1) = fy;
                reduced_forces(3*feature+2) = fz;
            });
        return;
    }
    Kokkos::parallel_for(
        "MACEKokkos::reduce_foundation_pipeline_atom_forces",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_nodes),
        KOKKOS_LAMBDA (const int row) {
            // A row owns a receiver index; its force row is that receiver's
            // feature node, which differs from the index once receivers are a
            // subset of the feature nodes.
            const int receiver = receiver_features(row_to_node(row));
            double sum[3] = {0.0, 0.0, 0.0};
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row+1);
            for (int edge=begin; edge<end; ++edge) {
                const int source = neigh_indices(edge);
                for (int component=0; component<3; ++component) {
                    const double force = static_cast<double>(
                        compact_forces(3*edge+component));
                    Kokkos::atomic_add(
                        &reduced_forces(3*source+component), force);
                    sum[component] += force;
                }
            }
            for (int component=0; component<3; ++component)
                Kokkos::atomic_add(
                    &reduced_forces(3*receiver+component), -sum[component]);
        });
}

namespace {

// One cooperative traversal produces all nine unsymmetrized native stress
// components: per compact edge the packed direction and radius are widened
// to double before multiplication, products accumulate in double with the
// existing component order and per-row ascending edge order, and the
// -1/volume scale applies per term (so power-of-two volume ratios rescale
// exactly).
template <typename ExecutionSpace, typename Precision>
struct FoundationPipelineStressFunctor {
    using execution_space = ExecutionSpace;
    struct value_type {
        double component[9];
    };
    Kokkos::View<const int*> receiver_offsets;
    Kokkos::View<const Precision*> geometry;
    Kokkos::View<const Precision*> compact_forces;
    double scale;
    // A tiled fold walks its own rows; every per-edge view is indexed by the
    // tile-local edge, so the segment's global offsets are rebased.
    int row_begin = 0;
    int edge_base = 0;
    KOKKOS_INLINE_FUNCTION
    void operator()(const int row, value_type& value) const {
        const int begin = receiver_offsets(row_begin+row)-edge_base;
        const int end = receiver_offsets(row_begin+row+1)-edge_base;
        for (int edge=begin; edge<end; ++edge) {
            const double displacement[3] = {
                static_cast<double>(geometry(4*edge))
                    *static_cast<double>(geometry(4*edge+3)),
                static_cast<double>(geometry(4*edge+1))
                    *static_cast<double>(geometry(4*edge+3)),
                static_cast<double>(geometry(4*edge+2))
                    *static_cast<double>(geometry(4*edge+3))};
            const double force[3] = {
                static_cast<double>(compact_forces(3*edge)),
                static_cast<double>(compact_forces(3*edge+1)),
                static_cast<double>(compact_forces(3*edge+2))};
            for (int force_component=0; force_component<3; ++force_component)
                for (int vector_component=0; vector_component<3;
                     ++vector_component)
                    value.component[force_component*3+vector_component] +=
                        scale*force[force_component]
                            *displacement[vector_component];
        }
    }
    KOKKOS_INLINE_FUNCTION
    void join(value_type& destination, const value_type& source) const {
        for (int component=0; component<9; ++component)
            destination.component[component] += source.component[component];
    }
    KOKKOS_INLINE_FUNCTION
    void init(value_type& value) const {
        for (int component=0; component<9; ++component)
            value.component[component] = 0.0;
    }
};

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
// Raw accelerator mirror of the functor above, shaped like the upstream
// k_outputs stress tail: 128-thread blocks, one 32-lane warp per receiver
// row and four warps per block. Each lane walks the row's compact edges
// with the same [x,y,z,r] geometry and [fx,fy,fz] force widening as the
// functor, accumulates the six symmetric virial sums in double,
// warp-reduces them, stages the per-warp partials in static shared
// storage, and the first nine threads atomically fold the block sums into
// the force-major stress_tensor[9] slots with -1/volume applied once per
// contribution. The caller must zero stress_tensor before the launch.
constexpr int foundation_stress_block_warps =
    foundation_stress_block_threads/32;

__device__ __forceinline__ double foundation_stress_warp_sum(double value) {
#if defined(KOKKOS_ENABLE_HIP)
    // Keep the two halves of a wave64 independent, as in the force fold.
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor(value, offset, 32);
#else
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor_sync(~0u, value, offset);
#endif
    return value;
}

template <typename Precision>
__global__ void foundation_pipeline_stress_kernel(
    const int* receiver_offsets,
    const Precision* geometry,
    const Precision* forces,
    double* stress,
    const int num_rows,
    const double scale)
{
    __shared__ double partials[6][foundation_stress_block_warps];
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    double virial[6] = {};
    if (row < num_rows) {
        for (int edge=receiver_offsets[row]+lane;
             edge<receiver_offsets[row+1]; edge+=32) {
            const double x = static_cast<double>(geometry[4*edge])
                *static_cast<double>(geometry[4*edge+3]);
            const double y = static_cast<double>(geometry[4*edge+1])
                *static_cast<double>(geometry[4*edge+3]);
            const double z = static_cast<double>(geometry[4*edge+2])
                *static_cast<double>(geometry[4*edge+3]);
            const double fx = static_cast<double>(forces[3*edge]);
            const double fy = static_cast<double>(forces[3*edge+1]);
            const double fz = static_cast<double>(forces[3*edge+2]);
            virial[0] += x*fx;
            virial[1] += y*fy;
            virial[2] += z*fz;
            virial[3] += 0.5*(x*fy + y*fx);
            virial[4] += 0.5*(x*fz + z*fx);
            virial[5] += 0.5*(y*fz + z*fy);
        }
    }
    for (int component=0; component<6; ++component) {
        const double sum = foundation_stress_warp_sum(virial[component]);
        if (lane == 0)
            partials[component][warp] = sum;
    }
    __syncthreads();
    // stress_tensor is force-major: slot force*3+vector over native [x,y,z]
    // coordinates. The nine slots receive the six symmetric sums as
    // {xx,xy,xz,xy,yy,yz,xz,yz,zz}.
    if (threadIdx.x < 9) {
        static constexpr int source[9] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
        double sum = 0.0;
        for (int warp_partial=0;
             warp_partial<foundation_stress_block_warps; ++warp_partial)
            sum += partials[source[threadIdx.x]][warp_partial];
        atomicAdd(stress + threadIdx.x, scale*sum);
    }
}

// The deterministic stress fold, two stream-ordered launches replacing the
// tail atomicAdd above when the finalize transition's deterministic
// selection is on. The first launch computes each block's nine folded slot
// sums — the same per-warp virial accumulation and fixed-order warp fold
// as the kernel above — and writes them to its block's row of the
// partials buffer, one writer per partial, no atomics. The second launch
// adds the blocks' scale-applied contributions in block order and writes
// each stress slot exactly once.
template <typename Precision>
__global__ void foundation_pipeline_stress_partial_kernel(
    const int* receiver_offsets,
    const Precision* geometry,
    const Precision* forces,
    double* block_partials,
    const int num_rows)
{
    __shared__ double partials[6][foundation_stress_block_warps];
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    double virial[6] = {};
    if (row < num_rows) {
        for (int edge=receiver_offsets[row]+lane;
             edge<receiver_offsets[row+1]; edge+=32) {
            const double x = static_cast<double>(geometry[4*edge])
                *static_cast<double>(geometry[4*edge+3]);
            const double y = static_cast<double>(geometry[4*edge+1])
                *static_cast<double>(geometry[4*edge+3]);
            const double z = static_cast<double>(geometry[4*edge+2])
                *static_cast<double>(geometry[4*edge+3]);
            const double fx = static_cast<double>(forces[3*edge]);
            const double fy = static_cast<double>(forces[3*edge+1]);
            const double fz = static_cast<double>(forces[3*edge+2]);
            virial[0] += x*fx;
            virial[1] += y*fy;
            virial[2] += z*fz;
            virial[3] += 0.5*(x*fy + y*fx);
            virial[4] += 0.5*(x*fz + z*fx);
            virial[5] += 0.5*(y*fz + z*fy);
        }
    }
    for (int component=0; component<6; ++component) {
        const double sum = foundation_stress_warp_sum(virial[component]);
        if (lane == 0)
            partials[component][warp] = sum;
    }
    __syncthreads();
    // The same force-major slot mapping as the kernel above; the block's
    // folded sums land in this block's row of the partials buffer.
    if (threadIdx.x < 9) {
        static constexpr int source[9] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
        double sum = 0.0;
        for (int warp_partial=0;
             warp_partial<foundation_stress_block_warps; ++warp_partial)
            sum += partials[source[threadIdx.x]][warp_partial];
        block_partials[blockIdx.x*9+threadIdx.x] = sum;
    }
}

__global__ void foundation_pipeline_stress_ordered_kernel(
    const double* block_partials,
    double* stress,
    const unsigned blocks,
    const double scale)
{
    if (threadIdx.x < 9) {
        double sum = 0.0;
        for (unsigned block=0; block<blocks; ++block)
            sum += scale*block_partials[block*9+threadIdx.x];
        stress[threadIdx.x] = sum;
    }
}

#if defined(KOKKOS_ENABLE_HIP)
__device__ __forceinline__ float foundation_stress_warp_sum_f32(float value)
{
    for (int offset=16; offset>0; offset>>=1)
        value += __shfl_xor(value, offset, 32);
    return value;
}

__device__ __forceinline__ void foundation_stress_twosum_f32(
    float& sum, float& comp, const float y)
{
    const float t = __fadd_rn(sum, y);
    const float z = __fsub_rn(t, sum);
    comp = __fadd_rn(
        comp, __fadd_rn(__fsub_rn(sum, __fsub_rn(t, z)), __fsub_rn(y, z)));
    sum = t;
}

__global__ void __launch_bounds__(foundation_stress_block_threads)
foundation_pipeline_stress_partial_f32_kernel(
    const int* __restrict__ receiver_offsets,
    const float* __restrict__ geometry,
    const float* __restrict__ forces,
    float* __restrict__ block_partials,
    const int num_rows)
{
    __shared__ float partials[6][foundation_stress_block_warps];
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float virial[6] = {};
    if (row < num_rows) {
        const int begin = receiver_offsets[row];
        const int end = receiver_offsets[row+1];
        for (int edge=begin+lane; edge<end; edge+=32) {
            const float4 g = *reinterpret_cast<const float4*>(geometry + 4*edge);
            const float x = g.x * g.w;
            const float y = g.y * g.w;
            const float z = g.z * g.w;
            const float fx = forces[3*edge];
            const float fy = forces[3*edge+1];
            const float fz = forces[3*edge+2];
            virial[0] += x*fx;
            virial[1] += y*fy;
            virial[2] += z*fz;
            virial[3] += 0.5f*(x*fy + y*fx);
            virial[4] += 0.5f*(x*fz + z*fx);
            virial[5] += 0.5f*(y*fz + z*fy);
        }
    }
    #pragma unroll
    for (int component=0; component<6; ++component) {
        const float sum = foundation_stress_warp_sum_f32(virial[component]);
        if (lane == 0)
            partials[component][warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 9) {
        static constexpr int source[9] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
        float sum = 0.0f;
        #pragma unroll
        for (int warp_partial=0;
             warp_partial<foundation_stress_block_warps; ++warp_partial)
            sum += partials[source[threadIdx.x]][warp_partial];
        block_partials[static_cast<std::size_t>(blockIdx.x)*9 + threadIdx.x] = sum;
    }
}

__global__ void __launch_bounds__(64)
foundation_pipeline_stress_fold_f32_kernel(
    const float* __restrict__ block_partials,
    double* __restrict__ stress,
    const unsigned blocks,
    const double scale)
{
    __shared__ float sh_sum[64];
    __shared__ float sh_comp[64];
    const unsigned slot = blockIdx.x;
    const unsigned lane = threadIdx.x;
    float sum = 0.0f;
    float comp = 0.0f;
    for (unsigned block=lane; block<blocks; block+=64u)
        foundation_stress_twosum_f32(
            sum, comp, block_partials[static_cast<std::size_t>(block)*9 + slot]);
    sh_sum[lane] = sum;
    sh_comp[lane] = comp;
    __syncthreads();
    if (lane == 0u) {
        float total = 0.0f;
        float total_comp = 0.0f;
        for (unsigned i=0u; i<64u; ++i) {
            foundation_stress_twosum_f32(total, total_comp, sh_sum[i]);
            foundation_stress_twosum_f32(total, total_comp, sh_comp[i]);
        }
        stress[slot] = scale * (static_cast<double>(total)
            + static_cast<double>(total_comp));
    }
}
#endif

// Per-segment virial reduction over the species-row-sorted compact stream:
// one 32-lane warp per receiver row accumulates the six symmetric double
// virial components, reduces across the warp, looks up the owning segment
// from atom_offsets via row_to_node, and atomically folds the nine force-major
// stress slots into stress[9 * segment + slot].
template <typename Precision>
__global__ void foundation_pipeline_segmented_stress_kernel(
    const int* row_to_node,
    const int* receiver_offsets,
    const Precision* geometry,
    const Precision* forces,
    const std::int64_t* atom_offsets,
    const double* volumes,
    double* stress,
    const int num_rows,
    const std::size_t graph_count)
{
    __shared__ double partials[foundation_stress_block_warps][6];
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    double virial[6] = {};
    std::size_t segment = 0;
    if (row < num_rows) {
        const std::int64_t node = static_cast<std::int64_t>(row_to_node[row]);
        std::size_t lower = 0;
        std::size_t upper = graph_count;
        while (lower+1 < upper) {
            const std::size_t middle = (lower+upper)/2;
            if (node < atom_offsets[middle])
                upper = middle;
            else
                lower = middle;
        }
        segment = lower;
        for (int edge=receiver_offsets[row]+lane;
             edge<receiver_offsets[row+1]; edge+=32) {
            const double x = static_cast<double>(geometry[4*edge])
                *static_cast<double>(geometry[4*edge+3]);
            const double y = static_cast<double>(geometry[4*edge+1])
                *static_cast<double>(geometry[4*edge+3]);
            const double z = static_cast<double>(geometry[4*edge+2])
                *static_cast<double>(geometry[4*edge+3]);
            const double fx = static_cast<double>(forces[3*edge]);
            const double fy = static_cast<double>(forces[3*edge+1]);
            const double fz = static_cast<double>(forces[3*edge+2]);
            virial[0] += x*fx;
            virial[1] += y*fy;
            virial[2] += z*fz;
            virial[3] += 0.5*(x*fy + y*fx);
            virial[4] += 0.5*(x*fz + z*fx);
            virial[5] += 0.5*(y*fz + z*fy);
        }
    }
    for (int component=0; component<6; ++component) {
        const double sum = foundation_stress_warp_sum(virial[component]);
        if (lane == 0)
            partials[warp][component] = sum;
    }
#if defined(KOKKOS_ENABLE_HIP)
    __syncthreads();
#else
    __syncwarp();
#endif
    if (row < num_rows && lane < 9) {
        static constexpr int source[9] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
        const double scale = -1.0/volumes[segment];
        atomicAdd(
            stress + 9*segment + lane,
            scale*partials[warp][source[lane]]);
    }
}
#endif

} // namespace

template <typename Precision>
void MACEKokkos<Precision>::reduce_stress(
    const double volume,
    Kokkos::View<const double*> xyz)
{
    if (!std::isfinite(volume) || !(volume > 0.0) || xyz.extent(0)%3 != 0)
        throw std::invalid_argument("Stress reduction inputs are inconsistent.");
    const std::size_t num_edges = xyz.extent(0)/3;
    if (node_forces.extent(0) < 3*num_edges)
        throw std::invalid_argument(
            "Stress reduction exceeds the evaluated edge extent.");
    if (stress_tensor.extent(0) != 9)
        Kokkos::realloc(stress_tensor, 9);
    const auto reduced_stress = stress_tensor;
    const auto directed_forces = node_forces;
    const double scale = -1.0/volume;
    for (int component=0; component<9; ++component) {
        const int force_component = component/3;
        const int vector_component = component%3;
        Kokkos::parallel_reduce(
            "MACEKokkos::reduce_stress_component",
            Kokkos::RangePolicy<decltype(factorized_execution_space),
                Kokkos::IndexType<std::size_t>>(
                factorized_execution_space, 0, num_edges),
            KOKKOS_LAMBDA (const std::size_t edge, double& value) {
                value += scale*directed_forces(3*edge+force_component)
                    *xyz(3*edge+vector_component);
            },
            Kokkos::subview(reduced_stress, component));
    }
    compose_model_stress(volume);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_prepared_stress(
    const double volume,
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Stress reduction requires the current completed Execution R1 graph.");
    if (direct_foundation_pipeline_enabled) {
        reduce_foundation_pipeline_stress(volume, graph_generation);
        compose_model_stress(volume);
        return;
    }
    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active) {
        if (!single_layer_tiled_outputs_ready || !tiled_virial_accumulated
            || (dual_layer_tiled_plan_active
                ? dual_layer_workspace_virial.extent(0)
                : single_layer_workspace_virial.extent(0)) != 9)
            throw std::logic_error(
                "Single-layer tiled virial is not ready.");
        if (!std::isfinite(volume) || !(volume > 0.0))
            throw std::invalid_argument(
                "Single-layer tiled stress requires a positive finite volume.");
        if (stress_tensor.extent(0) != 9)
            Kokkos::realloc(stress_tensor, 9);
        const auto virial = dual_layer_tiled_plan_active
            ? dual_layer_workspace_virial : single_layer_workspace_virial;
        const auto stress = stress_tensor;
        Kokkos::parallel_for(
            "MACEKokkos::scale_single_layer_virial",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, 9),
            KOKKOS_LAMBDA (const int component) {
                stress(component) = virial(component)/volume;
            });
        compose_model_stress(volume);
        return;
    }
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64) {
        if (!std::isfinite(volume) || !(volume > 0.0)
            || execution_prepared_unit_direction.extent(0) < 3*num_edges
            || execution_prepared_r.extent(0) < num_edges)
            throw std::invalid_argument(
                "Compact stress reduction inputs are inconsistent.");
        if (node_forces.extent(0) < 3*num_edges)
            throw std::invalid_argument(
                "Stress reduction exceeds the evaluated edge extent.");
        if (stress_tensor.extent(0) != 9)
            Kokkos::realloc(stress_tensor, 9);
        const auto reduced_stress = stress_tensor;
        const auto directed_forces = node_forces;
        const auto unit_direction = execution_prepared_unit_direction;
        const auto radius = execution_prepared_r;
        const double scale = -1.0/volume;
#ifdef SYMMETRIX_ENABLE_METAL
        // Host fast path, compiled into the Metal build only.
        if constexpr (std::is_same_v<
                typename decltype(factorized_execution_space)::memory_space,
                Kokkos::HostSpace>) {
            // One host worker: a single edge pass keeps the per-component
            // summation order of the reductions below while their nine
            // independent accumulators overlap.
            if (factorized_execution_space.concurrency() == 1) {
                Kokkos::parallel_for(
                    "MACEKokkos::reduce_compact_stress",
                    Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                        factorized_execution_space, 0, 1),
                    [=] (int) {
                        double value[9] = {};
                        for (std::size_t edge=0; edge<num_edges; ++edge)
                            for (int component=0; component<9; ++component)
                                value[component] += scale
                                    *directed_forces(3*edge+component/3)
                                    *radius(edge)
                                    *static_cast<double>(
                                        unit_direction(3*edge+component%3));
                        for (int component=0; component<9; ++component)
                            reduced_stress(component) = value[component];
                    });
                compose_model_stress(volume);
                return;
            }
        }
#endif
        for (int component=0; component<9; ++component) {
            const int force_component = component/3;
            const int vector_component = component%3;
            Kokkos::parallel_reduce(
                "MACEKokkos::reduce_compact_stress_component",
                Kokkos::RangePolicy<decltype(factorized_execution_space),
                    Kokkos::IndexType<std::size_t>>(
                    factorized_execution_space, 0, num_edges),
                KOKKOS_LAMBDA (const std::size_t edge, double& value) {
                    value += scale*directed_forces(3*edge+force_component)
                        *radius(edge)
                        *static_cast<double>(
                            unit_direction(3*edge+vector_component));
                },
                Kokkos::subview(reduced_stress, component));
        }
        compose_model_stress(volume);
        return;
    }
    reduce_stress(
        volume,
        Kokkos::subview(
            execution_prepared_xyz,
            Kokkos::make_pair(std::size_t(0), 3*num_edges)));
}

template <typename Precision>
void MACEKokkos<Precision>::prepare_factorized_batch(
    const std::uint64_t graph_generation,
    const std::span<const std::int64_t> edge_offsets)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Batched stress requires the current prepared Execution R1 graph.");
    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (edge_offsets.size() < 2 || edge_offsets.front() != 0
        || edge_offsets.back() != static_cast<std::int64_t>(num_edges))
        throw std::invalid_argument(
            "Batched stress edge offsets do not cover the prepared graph.");
    for (std::size_t graph=0; graph+1<edge_offsets.size(); ++graph)
        if (edge_offsets[graph] < 0
            || edge_offsets[graph] > edge_offsets[graph+1])
            throw std::invalid_argument(
                "Batched stress edge offsets must be monotonic.");

    if (graph_generation == factorized_prepared_batch_graph_generation
        && edge_offsets.size()
            == execution_prepared_batch_edge_offsets_host.size()
        && std::equal(
            edge_offsets.begin(), edge_offsets.end(),
            execution_prepared_batch_edge_offsets_host.begin()))
        return;
    execution_prepared_batch_edge_offsets_host.assign(
        edge_offsets.begin(), edge_offsets.end());
    const auto host = Kokkos::View<
        const std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            edge_offsets.data(), edge_offsets.size());
    execution_prepared_batch_edge_offsets = Kokkos::View<std::int64_t*>(
        Kokkos::view_alloc(
            "MACE prepared batch edge offsets", Kokkos::WithoutInitializing),
        edge_offsets.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_batch_edge_offsets,
        host);
    factorized_prepared_batch_graph_generation = graph_generation;
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_prepared_batched_stress(
    const std::span<const double> volumes,
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation
        || graph_generation != factorized_prepared_batch_graph_generation
        || graph_generation != factorized_completed_evaluation_graph_generation)
        throw std::invalid_argument(
            "Batched stress requires the current completed batch graph.");
    if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active)
        throw std::logic_error(
            "Batched stress is unavailable for a fixed-workspace tiled plan.");
    const std::size_t graph_count =
        execution_prepared_batch_edge_offsets.extent(0)-1;
    if (volumes.size() != graph_count
        || !std::all_of(volumes.begin(), volumes.end(), [](const double volume) {
            return std::isfinite(volume) && volume > 0.0;
        }))
        throw std::invalid_argument(
            "Batched stress volumes are inconsistent.");

    const std::size_t num_edges = execution_prepared_neigh_indices.extent(0);
    if (node_forces.extent(0) < 3*num_edges)
        throw std::invalid_argument(
            "Batched stress reduction exceeds the evaluated edge extent.");
    const bool compact =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    if (compact
        && (execution_prepared_unit_direction.extent(0) < 3*num_edges
            || execution_prepared_r.extent(0) < num_edges))
        throw std::invalid_argument(
            "Compact batched stress geometry is inconsistent.");
    if (!compact && execution_prepared_xyz.extent(0) < 3*num_edges)
        throw std::invalid_argument(
            "Batched stress geometry is inconsistent.");

    if (execution_prepared_batch_volumes.extent(0) != graph_count)
        execution_prepared_batch_volumes = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "MACE prepared batch volumes", Kokkos::WithoutInitializing),
            graph_count);
    const auto volumes_host = Kokkos::View<
        const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            volumes.data(), volumes.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_batch_volumes,
        volumes_host);
    if (stress_tensor.extent(0) != 9*graph_count)
        Kokkos::realloc(stress_tensor, 9*graph_count);

    const auto reduced_stress = stress_tensor;
    const auto directed_forces = node_forces;
    const auto xyz = execution_prepared_xyz;
    const auto unit_direction = execution_prepared_unit_direction;
    const auto radius = execution_prepared_r;
    const auto offsets = execution_prepared_batch_edge_offsets;
    const auto device_volumes = execution_prepared_batch_volumes;
    using team_policy = Kokkos::TeamPolicy<
        decltype(factorized_execution_space)>;
    Kokkos::parallel_for(
        "MACEKokkos::reduce_batched_stress",
        team_policy(
            factorized_execution_space, 9*graph_count, Kokkos::AUTO),
        KOKKOS_LAMBDA (const typename team_policy::member_type& team) {
            const std::size_t owner = team.league_rank();
            const std::size_t graph = owner/9;
            const int component = owner%9;
            const int force_component = component/3;
            const int vector_component = component%3;
            const std::int64_t edge_begin = offsets(graph);
            const std::int64_t edge_end = offsets(graph+1);
            double value = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, edge_begin, edge_end),
                [&] (const std::int64_t edge, double& update) {
                    const std::size_t index = static_cast<std::size_t>(edge);
                    const double vector = compact
                        ? radius(index)*static_cast<double>(
                            unit_direction(3*index+vector_component))
                        : xyz(3*index+vector_component);
                    update += directed_forces(3*index+force_component)*vector;
                },
                value);
            Kokkos::single(Kokkos::PerTeam(team), [&] () {
                reduced_stress(owner) = -value/device_volumes(graph);
            });
        });
    compose_model_segmented_stress(volumes);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_stress(
    const double volume, const std::uint64_t graph_generation)
{
    if (!std::isfinite(volume) || !(volume > 0.0))
        throw std::invalid_argument("Stress reduction inputs are inconsistent.");
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Stress reduction requires the current completed Execution R1 graph.");
    validate_foundation_pipeline_active_stream(graph_generation, true);
    const int num_rows =
        static_cast<int>(execution_prepared_node_types.extent(0));
    if (stress_tensor.extent(0) != 9)
        Kokkos::realloc(stress_tensor, 9);
    const auto reduced_stress = stress_tensor;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            decltype(factorized_execution_space), Kokkos::Cuda>) {
#elif defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<
            decltype(factorized_execution_space), Kokkos::HIP>) {
#endif
        // The raw kernel accumulates into stress_tensor with device
        // atomics, so zero it on the execution stream the launch below
        // joins; the ordered fold below writes each slot once, so the
        // zero is the default kernel's requirement. The Kokkos
        // functor/reduction below remains the host fallback.
        Kokkos::deep_copy(factorized_execution_space, reduced_stress, 0.0);
        if (num_rows > 0) {
            const std::size_t stress_threads =
                32*static_cast<std::size_t>(num_rows);
            const unsigned blocks = static_cast<unsigned>(
                (stress_threads + foundation_stress_block_threads - 1)
                    /foundation_stress_block_threads);
            // The same selection that takes the ordered finalize
            // (execute_foundation_pipeline_impl reads the same accessor
            // at the finalize transition): a reverse stage module naming
            // the deterministic variant folds the stress blocks in a
            // fixed order instead of today's unordered atomicAdd tail.
            // The evaluator's accessor names the two reverse-radial slots
            // and the spelling once.
            const bool ordered_fold =
                foundation_pipeline_deterministic_variant_loaded();
            const auto launch_ordered = [&] (auto stream) {
                const std::size_t partials_needed =
                    9*static_cast<std::size_t>(blocks);
                if (foundation_pipeline_stress_block_partials.extent(0)
                        < partials_needed)
                    Kokkos::realloc(
                        foundation_pipeline_stress_block_partials,
                        partials_needed);
                foundation_pipeline_stress_partial_kernel<Precision><<<
                    blocks, foundation_stress_block_threads, 0, stream>>>(
                    foundation_pipeline_receiver_offsets.data(),
                    foundation_pipeline_geometry.data(),
                    foundation_pipeline_directed_forces.data(),
                    foundation_pipeline_stress_block_partials.data(),
                    num_rows);
                foundation_pipeline_stress_ordered_kernel<<<
                    1, 32, 0, stream>>>(
                    foundation_pipeline_stress_block_partials.data(),
                    reduced_stress.data(),
                    blocks,
                    -1.0/volume);
            };
            const auto launch_plain = [&] (auto stream) {
                foundation_pipeline_stress_kernel<Precision><<<
                    blocks, foundation_stress_block_threads, 0, stream>>>(
                    foundation_pipeline_receiver_offsets.data(),
                    foundation_pipeline_geometry.data(),
                    foundation_pipeline_directed_forces.data(),
                    reduced_stress.data(),
                    num_rows,
                    -1.0/volume);
            };
#if defined(KOKKOS_ENABLE_CUDA)
            if constexpr (std::is_same_v<
                    decltype(factorized_execution_space), Kokkos::Cuda>) {
                if (ordered_fold)
                    launch_ordered(factorized_execution_space.cuda_stream());
                else
                    launch_plain(factorized_execution_space.cuda_stream());
                const cudaError_t launch_status = cudaGetLastError();
                if (launch_status != cudaSuccess)
                    throw std::runtime_error(
                        "MACEKokkos::reduce_foundation_pipeline_stress CUDA "
                        "launch failed: "
                        +std::string(cudaGetErrorString(launch_status)));
            }
#endif
#if defined(KOKKOS_ENABLE_HIP)
            if constexpr (std::is_same_v<
                    decltype(factorized_execution_space), Kokkos::HIP>) {
                const auto& hip_prop =
                    factorized_execution_space.hip_device_prop();
                const auto hip_caps =
                    symmetrix::execution::hip_target_capabilities(
                        normalize_hip_agent_target(hip_prop.gcnArchName)
                            .base_isa,
                        hip_prop.warpSize);
                const bool use_ordered_fp64_stress =
                    ordered_fold
                    || (hip_caps.has_native_fp64
                        && !hip_caps.has_native_fp64_atomics);
                const bool use_softfloat_f32_stress =
                    std::is_same_v<Precision, float>
                    && !use_ordered_fp64_stress
                    && !hip_caps.has_native_fp64;
                if (use_ordered_fp64_stress) {
                    launch_ordered(factorized_execution_space.hip_stream());
                } else if (use_softfloat_f32_stress) {
                    if constexpr (std::is_same_v<Precision, float>) {
                        const auto stream =
                            factorized_execution_space.hip_stream();
                        const std::size_t partials_needed =
                            9*static_cast<std::size_t>(blocks);
                        if (foundation_pipeline_stress_block_partials_f32
                                .extent(0) < partials_needed)
                            Kokkos::realloc(
                                foundation_pipeline_stress_block_partials_f32,
                                partials_needed);
                        foundation_pipeline_stress_partial_f32_kernel<<<
                            blocks, foundation_stress_block_threads, 0,
                            stream>>>(
                            foundation_pipeline_receiver_offsets.data(),
                            foundation_pipeline_geometry.data(),
                            foundation_pipeline_directed_forces.data(),
                            foundation_pipeline_stress_block_partials_f32
                                .data(),
                            num_rows);
                        foundation_pipeline_stress_fold_f32_kernel<<<
                            9u, 64u, 0, stream>>>(
                            foundation_pipeline_stress_block_partials_f32
                                .data(),
                            reduced_stress.data(),
                            blocks,
                            -1.0/volume);
                    }
                } else {
                    launch_plain(factorized_execution_space.hip_stream());
                }
                const hipError_t launch_status = hipGetLastError();
                if (launch_status != hipSuccess)
                    throw std::runtime_error(
                        "MACEKokkos::reduce_foundation_pipeline_stress HIP "
                        "launch failed: "
                        +std::string(hipGetErrorString(launch_status)));
            }
#endif
        }
        return;
    }
#endif
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if (foundation_pipeline_deterministic_variant_loaded()) {
        const double scale = -1.0/volume;
        const auto receiver_offsets = foundation_pipeline_receiver_offsets;
        const auto geometry = foundation_pipeline_geometry;
        const auto compact_forces = foundation_pipeline_directed_forces;
        std::vector<double> row_partials(
            9*static_cast<std::size_t>(num_rows), 0.0);
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
            partials_view(row_partials.data(), row_partials.size());
        Kokkos::parallel_for(
            "MACEKokkos::reduce_foundation_pipeline_stress_ordered",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, num_rows),
            KOKKOS_LAMBDA (const int row) {
                double local[9] = {};
                const int begin = receiver_offsets(row);
                const int end = receiver_offsets(row+1);
                for (int edge=begin; edge<end; ++edge) {
                    const double displacement[3] = {
                        static_cast<double>(geometry(4*edge))
                            *static_cast<double>(geometry(4*edge+3)),
                        static_cast<double>(geometry(4*edge+1))
                            *static_cast<double>(geometry(4*edge+3)),
                        static_cast<double>(geometry(4*edge+2))
                            *static_cast<double>(geometry(4*edge+3))};
                    const double force[3] = {
                        static_cast<double>(compact_forces(3*edge)),
                        static_cast<double>(compact_forces(3*edge+1)),
                        static_cast<double>(compact_forces(3*edge+2))};
                    for (int fc=0; fc<3; ++fc)
                        for (int vc=0; vc<3; ++vc)
                            local[fc*3+vc] +=
                                scale*force[fc]*displacement[vc];
                }
                for (int component=0; component<9; ++component)
                    partials_view(
                        9*static_cast<std::size_t>(row)+component)
                        = local[component];
            });
        factorized_execution_space.fence(
            "Foundation pipeline ordered host stress partials");
        for (int component=0; component<9; ++component) {
            double total = 0.0;
            for (int row=0; row<num_rows; ++row)
                total += row_partials[
                    9*static_cast<std::size_t>(row)+component];
            reduced_stress(component) = total;
        }
        return;
    }
#endif
    using stress_functor = FoundationPipelineStressFunctor<
        decltype(factorized_execution_space), Precision>;
    using stress_value = typename stress_functor::value_type;
    Kokkos::View<stress_value, Kokkos::MemoryUnmanaged> stress_values(
        reinterpret_cast<stress_value*>(reduced_stress.data()));
    Kokkos::parallel_reduce(
        "MACEKokkos::reduce_foundation_pipeline_stress",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_rows),
        stress_functor{
            foundation_pipeline_receiver_offsets,
            foundation_pipeline_geometry,
            foundation_pipeline_directed_forces,
            -1.0/volume},
        stress_values);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_segmented_stress(
    const std::span<const std::int64_t> atom_offsets,
    const std::span<const double> volumes,
    const std::uint64_t graph_generation)
{
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Segmented stress reduction requires the current completed "
            "Execution R1 graph.");
    validate_foundation_pipeline_active_stream(graph_generation, true);
    const int num_rows =
        static_cast<int>(execution_prepared_node_types.extent(0));
    if (atom_offsets.size() < 2
        || atom_offsets.front() != 0
        || atom_offsets.back() != static_cast<std::int64_t>(num_rows))
        throw std::invalid_argument(
            "Segmented stress atom offsets do not cover the prepared graph.");
    const std::size_t graph_count = atom_offsets.size()-1;
    for (std::size_t graph=0; graph<graph_count; ++graph)
        if (atom_offsets[graph] < 0
            || atom_offsets[graph] > atom_offsets[graph+1])
            throw std::invalid_argument(
                "Segmented stress atom offsets must be monotonic.");
    if (volumes.size() != graph_count
        || !std::all_of(volumes.begin(), volumes.end(), [](const double volume) {
            return std::isfinite(volume) && volume > 0.0;
        }))
        throw std::invalid_argument(
            "Segmented stress volumes are inconsistent.");

    if (foundation_pipeline_batch_atom_offsets_generation != graph_generation
        || foundation_pipeline_batch_atom_offsets_host.size()
            != atom_offsets.size()
        || !std::equal(
            atom_offsets.begin(), atom_offsets.end(),
            foundation_pipeline_batch_atom_offsets_host.begin())) {
        foundation_pipeline_batch_atom_offsets_host.assign(
            atom_offsets.begin(), atom_offsets.end());
        if (foundation_pipeline_batch_atom_offsets.extent(0)
            != atom_offsets.size())
            foundation_pipeline_batch_atom_offsets =
                Kokkos::View<std::int64_t*>(
                    Kokkos::view_alloc(
                        "Foundation segmented stress atom offsets",
                        Kokkos::WithoutInitializing),
                    atom_offsets.size());
        const auto offsets_host = Kokkos::View<
            const std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                atom_offsets.data(), atom_offsets.size());
        Kokkos::deep_copy(
            factorized_execution_space,
            foundation_pipeline_batch_atom_offsets,
            offsets_host);
        foundation_pipeline_batch_atom_offsets_generation = graph_generation;
    }
    if (execution_prepared_batch_volumes.extent(0) != graph_count)
        execution_prepared_batch_volumes = Kokkos::View<double*>(
            Kokkos::view_alloc(
                "MACE prepared batch volumes", Kokkos::WithoutInitializing),
            graph_count);
    const auto volumes_host = Kokkos::View<
        const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
            volumes.data(), volumes.size());
    Kokkos::deep_copy(
        factorized_execution_space,
        execution_prepared_batch_volumes,
        volumes_host);
    reduce_foundation_pipeline_segmented_stress_device(
        foundation_pipeline_batch_atom_offsets,
        execution_prepared_batch_volumes, graph_generation);
    compose_model_segmented_stress(volumes);
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_segmented_field_adj(
    const std::span<const std::int64_t> atom_offsets,
    const std::uint64_t graph_generation)
{
    if (!has_field_coupling)
        throw std::invalid_argument(
            "Segmented field adjoint reduction requires a MACEField model.");
    if (graph_generation == 0
        || graph_generation != factorized_completed_evaluation_graph_generation
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Segmented field adjoint requires the current completed graph.");
    const int num_rows =
        static_cast<int>(execution_prepared_node_types.extent(0));
    if (atom_offsets.size() < 2 || atom_offsets.front() != 0
        || atom_offsets.back() != static_cast<std::int64_t>(num_rows))
        throw std::invalid_argument(
            "Segmented field adjoint atom offsets do not cover the graph.");
    const std::size_t graph_count = atom_offsets.size()-1;
    for (std::size_t graph=0; graph<graph_count; ++graph)
        if (atom_offsets[graph] < 0
            || atom_offsets[graph] > atom_offsets[graph+1])
            throw std::invalid_argument(
                "Segmented field adjoint atom offsets must be monotonic.");
    if (foundation_pipeline_field_row_adj.extent(0)
        < 3*static_cast<std::size_t>(num_rows))
        throw std::logic_error(
            "Per-row field adjoints are unavailable for segmented reduction.");

    if (foundation_pipeline_batch_atom_offsets_generation != graph_generation
        || foundation_pipeline_batch_atom_offsets_host.size()
            != atom_offsets.size()
        || !std::equal(
            atom_offsets.begin(), atom_offsets.end(),
            foundation_pipeline_batch_atom_offsets_host.begin())) {
        foundation_pipeline_batch_atom_offsets_host.assign(
            atom_offsets.begin(), atom_offsets.end());
        if (foundation_pipeline_batch_atom_offsets.extent(0)
            != atom_offsets.size())
            foundation_pipeline_batch_atom_offsets =
                Kokkos::View<std::int64_t*>(
                    Kokkos::view_alloc(
                        "Foundation segmented atom offsets",
                        Kokkos::WithoutInitializing),
                    atom_offsets.size());
        const auto offsets_host = Kokkos::View<
            const std::int64_t*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                atom_offsets.data(), atom_offsets.size());
        Kokkos::deep_copy(
            factorized_execution_space,
            foundation_pipeline_batch_atom_offsets,
            offsets_host);
        foundation_pipeline_batch_atom_offsets_generation = graph_generation;
    }
    if (foundation_pipeline_segmented_field_adj.extent(0) < 3*graph_count)
        Kokkos::realloc(
            Kokkos::WithoutInitializing,
            foundation_pipeline_segmented_field_adj, 3*graph_count);
    auto seg_adj = Kokkos::subview(
        foundation_pipeline_segmented_field_adj,
        Kokkos::make_pair(std::size_t(0), 3*graph_count));
    Kokkos::deep_copy(factorized_execution_space, seg_adj, 0.0);

    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto row_adj = foundation_pipeline_field_row_adj;
    const auto device_offsets = foundation_pipeline_batch_atom_offsets;
    Kokkos::parallel_for(
        "MACEKokkos::reduce_foundation_pipeline_segmented_field_adj",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_rows),
        KOKKOS_LAMBDA (const int row) {
            const std::int64_t node = static_cast<std::int64_t>(row_to_node(row));
            std::size_t lower = 0;
            std::size_t upper = graph_count;
            while (lower+1 < upper) {
                const std::size_t middle = (lower+upper)/2;
                if (node < device_offsets(middle))
                    upper = middle;
                else
                    lower = middle;
            }
            for (int component=0; component<3; ++component)
                Kokkos::atomic_add(
                    &seg_adj(3*lower+component),
                    row_adj(3*row+component));
        });
}

// Offsets and positive volumes are validated by the owning session.
template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_segmented_stress_device(
    Kokkos::View<const std::int64_t*> device_atom_offsets,
    Kokkos::View<const double*> device_volumes,
    const std::uint64_t graph_generation)
{
    validate_foundation_pipeline_active_stream(graph_generation, true);
    const int num_rows = static_cast<int>(execution_prepared_node_types.extent(0));
    const std::size_t graph_count = device_volumes.extent(0);
    if (graph_count == 0 || device_atom_offsets.extent(0) != graph_count+1)
        throw std::invalid_argument("Inconsistent device segment extents.");
    if (stress_tensor.extent(0) != 9*graph_count)
        Kokkos::realloc(stress_tensor, 9*graph_count);
    Kokkos::deep_copy(factorized_execution_space, stress_tensor, 0.0);
    if (num_rows == 0)
        return;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<
            decltype(factorized_execution_space), Kokkos::Cuda>) {
        const std::size_t stress_threads =
            32*static_cast<std::size_t>(num_rows);
        const unsigned blocks = static_cast<unsigned>(
            (stress_threads + foundation_stress_block_threads - 1)
                /foundation_stress_block_threads);
        foundation_pipeline_segmented_stress_kernel<Precision><<<
            blocks, foundation_stress_block_threads, 0,
            factorized_execution_space.cuda_stream()>>>(
            foundation_pipeline_row_to_node.data(),
            foundation_pipeline_receiver_offsets.data(),
            foundation_pipeline_geometry.data(),
            foundation_pipeline_directed_forces.data(),
            device_atom_offsets.data(),
            device_volumes.data(),
            stress_tensor.data(),
            num_rows,
            graph_count);
        const cudaError_t launch_status = cudaGetLastError();
        if (launch_status != cudaSuccess)
            throw std::runtime_error(
                "MACEKokkos::reduce_foundation_pipeline_segmented_stress CUDA "
                "launch failed: "
                +std::string(cudaGetErrorString(launch_status)));
        return;
    }
#endif
    const auto row_to_node = foundation_pipeline_row_to_node;
    const auto receiver_offsets = foundation_pipeline_receiver_offsets;
    const auto geometry = foundation_pipeline_geometry;
    const auto compact_forces = foundation_pipeline_directed_forces;
    const auto reduced_stress = stress_tensor;
    Kokkos::parallel_for(
        "MACEKokkos::reduce_foundation_pipeline_segmented_stress",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, num_rows),
        KOKKOS_LAMBDA (const int row) {
            const std::int64_t node = static_cast<std::int64_t>(row_to_node(row));
            std::size_t lower = 0;
            std::size_t upper = graph_count;
            while (lower+1 < upper) {
                const std::size_t middle = (lower+upper)/2;
                if (node < device_atom_offsets(middle))
                    upper = middle;
                else
                    lower = middle;
            }
            const double scale = -1.0/device_volumes(lower);
            double local_stress[9] = {
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row+1);
            for (int edge=begin; edge<end; ++edge) {
                const double radius = static_cast<double>(geometry(4*edge+3));
                const double displacement[3] = {
                    static_cast<double>(geometry(4*edge))*radius,
                    static_cast<double>(geometry(4*edge+1))*radius,
                    static_cast<double>(geometry(4*edge+2))*radius};
                const double force[3] = {
                    static_cast<double>(compact_forces(3*edge)),
                    static_cast<double>(compact_forces(3*edge+1)),
                    static_cast<double>(compact_forces(3*edge+2))};
                for (int force_component=0; force_component<3; ++force_component)
                    for (int vector_component=0; vector_component<3;
                         ++vector_component)
                        local_stress[force_component*3+vector_component] +=
                            scale*force[force_component]
                                *displacement[vector_component];
            }
            for (int component=0; component<9; ++component)
                Kokkos::atomic_add(
                    &reduced_stress(9*lower+component),
                    local_stress[component]);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::reduce_foundation_pipeline_stress_window(
    const double volume, const std::uint64_t graph_generation,
    const int row_begin, const int row_count, const int edge_base,
    const bool zero)
{
    if (!std::isfinite(volume) || !(volume > 0.0))
        throw std::invalid_argument("Stress reduction inputs are inconsistent.");
    if (graph_generation == 0
        || graph_generation != factorized_prepared_graph_generation)
        throw std::invalid_argument(
            "Stress reduction requires the current prepared Execution R1 "
            "graph.");
    validate_foundation_pipeline_active_stream(graph_generation, false);
    if (stress_tensor.extent(0) != 9)
        Kokkos::realloc(stress_tensor, 9);
    if (zero)
        Kokkos::deep_copy(factorized_execution_space, stress_tensor, 0.0);
    const auto reduced_stress = stress_tensor;
    using stress_functor = FoundationPipelineStressFunctor<
        decltype(factorized_execution_space), Precision>;
    using stress_value = typename stress_functor::value_type;
    // The tile's nine unsymmetrized components fold here, then join the
    // once-zeroed tensor: each tile's partial is one value, so the add is one
    // atomic per component per tile. The result is a rank-0 View: a scalar
    // reduction with a View result type requires one on every Kokkos this
    // repository builds against (LAMMPS's bundled Kokkos static-asserts a
    // rank-1 result away).
    Kokkos::View<stress_value> partial(
        "foundation tile stress partial");
    Kokkos::parallel_reduce(
        "MACEKokkos::reduce_foundation_pipeline_stress_window",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, row_count),
        stress_functor{
            foundation_pipeline_receiver_offsets,
            foundation_pipeline_geometry,
            foundation_pipeline_directed_forces,
            -1.0/volume,
            row_begin,
            edge_base},
        partial);
    Kokkos::parallel_for(
        "MACEKokkos::add_foundation_pipeline_tile_stress",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, 1),
        KOKKOS_LAMBDA (const int) {
            for (int component=0; component<9; ++component)
                Kokkos::atomic_add(
                    &reduced_stress(component),
                    partial().component[component]);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::compute_node_energies_forces(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const std::uint64_t execution_graph_generation)
{
    require_whole_module_graph();
    const auto evaluation_start = std::chrono::steady_clock::now();
    model_evaluation_graph_generation = execution_graph_generation;
    begin_model_evaluation(num_nodes);
    if (alchemical_weights_active() && execution_graph_generation == 0)
        throw std::invalid_argument(
            "Alchemical evaluation requires the current prepared direct graph token.");
    if (direct_foundation_pipeline_enabled && execution_graph_generation == 0)
        throw std::invalid_argument(
            "direct_foundation_pipeline requires a nonzero prepared graph token.");
    const bool pipeline_positions_geometry = direct_foundation_pipeline_enabled
        && foundation_pipeline_positions_geometry_generation != 0
        && foundation_pipeline_positions_geometry_generation
            == factorized_prepared_graph_generation;
    if (execution_graph_generation != 0) {
        if (!uses_prepared_execution(streamed_edges))
            throw std::invalid_argument(
                "An execution graph token requires streamed_edges='direct'.");
        if (execution_graph_generation != factorized_prepared_graph_generation
            || factorized_schedule_dirty)
            throw std::invalid_argument(
                "Execution R1 graph token is stale; prepare the graph again.");
        const std::size_t graph_edges =
            execution_prepared_neigh_indices.extent(0);
        const bool tiled_workspace = single_layer_tiled_plan_active
            || dual_layer_tiled_plan_active;
        const bool invalid_radius_extent = tiled_workspace
            ? r.extent(0) < static_cast<std::size_t>(
                dual_layer_tiled_plan_active
                    ? dual_layer_workspace_active_edge_capacity
                    : single_layer_workspace_active_edge_capacity)
            : (!pipeline_positions_geometry && r.extent(0) != graph_edges);
        if (num_nodes != static_cast<int>(execution_prepared_node_types.extent(0))
            || invalid_radius_extent
            || (!tiled_workspace && !use_compact_edge_geometry()
                && xyz.extent(0) < 3*graph_edges))
            throw std::invalid_argument(
                "Execution R1 prepared coordinates do not match the graph extents.");
        node_types = execution_prepared_node_types;
        num_neigh = execution_prepared_num_neigh;
        neigh_indices = execution_prepared_neigh_indices;
        neigh_types = execution_prepared_neigh_types;
        factorized_prepared_evaluation_count += 1;
        factorized_topology_validation_skip_count += 1;
    } else if (uses_prepared_execution(streamed_edges)) {
        factorized_fallback_evaluation_count += 1;
    }
    // Tiled plans rebuild edge geometry per tile from a registered source and return
    // per-atom forces; edge vectors that are neither registered nor the prepared
    // workspace would be ignored.
    if ((single_layer_tiled_plan_active || dual_layer_tiled_plan_active)
        && xyz.extent(0) != 0
        && xyz.data() != single_layer_explicit_xyz_device.data()
        && xyz.data() != execution_prepared_xyz.data())
        throw std::invalid_argument(
            "A fixed-workspace tiled plan rebuilds edge geometry from positions and "
            "does not read edge vectors passed to compute_node_energies_forces.");
    if (direct_foundation_pipeline_enabled) {
        refuse_single_cursor_on_two_layer_ghost_graph();
        if (!foundation_pipeline_admitted(
                num_nodes, static_cast<int>(neigh_indices.extent(0)),
                node_types, num_neigh, neigh_indices, neigh_types, xyz, r))
            throw std::runtime_error(
                alchemical_weights_active()
                ? "Staged alchemical weights require an admitted stage bundle and "
                  "a complete prepared graph; the graph is not admitted."
                : "direct_foundation_pipeline was requested but the complete prepared graph is not admitted.");
    }

    validate_graph_cardinality(
        static_cast<std::size_t>(num_nodes),
        execution_graph_generation == 0
            ? static_cast<std::size_t>(num_nodes)
            : static_cast<std::size_t>(execution_prepared_num_feature_nodes),
        neigh_indices.extent(0));

    prepare_mh0_state_policy_views();
    begin_factorized_production_evaluation();
    single_layer_tiled_outputs_ready = false;
    tiled_virial_accumulated = tiled_virial_requested;
    const std::size_t directed_force_extent = 3*r.extent(0);
    if (execution_graph_generation != 0
        && uses_prepared_execution(streamed_edges)) {
        ensure_execution_result_capacity(
            num_nodes, execution_prepared_num_feature_nodes,
            direct_foundation_pipeline_enabled
                ? static_cast<int>(execution_prepared_neigh_indices.extent(0))
                : static_cast<int>(r.extent(0)));
    } else {
        if (node_energies_storage.data() != nullptr
            || node_forces_storage.data() != nullptr) {
            Kokkos::fence("Release prepared execution result capacity");
            node_energies = {};
            node_forces = {};
            node_energies_storage = {};
            node_forces_storage = {};
        }
        if (node_energies.size() != num_nodes)
            Kokkos::realloc(node_energies, num_nodes);
        if (node_forces.size() != directed_force_extent)
            Kokkos::realloc(node_forces, directed_force_extent);
    }
    if (direct_foundation_pipeline_enabled
        && node_energies.extent(0) < static_cast<std::size_t>(num_nodes))
        throw std::logic_error(
            "Prepared foundation pipeline result views are undersized.");
    if (uses_prepared_execution(streamed_edges)) {
        if (!direct_foundation_pipeline_enabled)
            Kokkos::deep_copy(factorized_execution_space, node_energies, 0.0);
        Kokkos::deep_copy(factorized_execution_space, node_forces, 0.0);
        if (single_layer_tiled_plan_active || dual_layer_tiled_plan_active) {
            Kokkos::deep_copy(factorized_execution_space, atom_forces, 0.0);
            Kokkos::deep_copy(
                factorized_execution_space,
                dual_layer_tiled_plan_active
                    ? dual_layer_workspace_virial
                    : single_layer_workspace_virial,
                0.0);
        }
    } else {
        // Same C-path ZBL initializer contract as the prepared branch.
        if (!direct_foundation_pipeline_enabled)
            Kokkos::deep_copy(node_energies, 0.0);
        Kokkos::deep_copy(node_forces, 0.0);
    }
    begin_execution_parameter_gradients();

    if (uses_prepared_execution(streamed_edges)
        && execution_graph_generation == 0)
        prepare_factorized_schedule(
            num_nodes, static_cast<int>(neigh_indices.extent(0)),
            num_neigh, neigh_indices);
    if (direct_foundation_pipeline_enabled) {
        // One producer owns compact geometry, inverse densities, directed
        // forces, and node-energy initialization for production and cursors.
        foundation_pipeline_begin(
            num_nodes, xyz, r, pipeline_positions_geometry);
    } else if (has_zbl && !single_layer_tiled_plan_active
        && !dual_layer_tiled_plan_active) {
        if (use_compact_edge_geometry())
            zbl.compute_ZBL(
                factorized_execution_space,
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r,
                execution_prepared_unit_direction, node_energies, node_forces,
                0, alchemical_node_weights, alchemical_edge_weights);
        else if (use_factorized_async_inference())
            zbl.compute_ZBL(
                factorized_execution_space,
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r, xyz,
                node_energies, node_forces,
                0, alchemical_node_weights, alchemical_edge_weights);
        else
            zbl.compute_ZBL(
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, r, xyz, node_energies, node_forces);
    }
    if (uses_prepared_execution(streamed_edges))
        begin_factorized_observation(
            num_nodes, static_cast<int>(neigh_indices.extent(0)));
    if (!single_layer_tiled_plan_active && !dual_layer_tiled_plan_active
        && !direct_foundation_pipeline_enabled)
        // The pipeline stages harmonics from packed edge geometry inside
        // the generated R0 kernels, so C never runs the separate compute_Y
        // pass.
        compute_Y(xyz, r, use_factorized_async_inference());

    // The whole-pipeline request is checked above, before any result mutation.
    if (direct_foundation_pipeline_enabled) {
        execute_foundation_pipeline(num_nodes);
        factorized_evaluation_fence_count += 1;
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
        if (execution_graph_generation != 0)
            complete_factorized_prepared_evaluation(execution_graph_generation);
        return;
    }

    if (dual_layer_tiled_plan_active) {
        compute_dual_layer_tiled(
            num_nodes, node_types, num_neigh, neigh_indices, xyz, r);
        factorized_execution_space.fence(
            "Dual-layer tiled energy and force evaluation");
        factorized_evaluation_fence_count += 1;
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
        if (execution_graph_generation != 0)
            complete_factorized_prepared_evaluation(execution_graph_generation);
        return;
    }

    if (single_layer_tiled_plan_active) {
        compute_single_layer_tiled(
            num_nodes, node_types, num_neigh, neigh_types, xyz, r);
        factorized_execution_space.fence(
            "Single-layer tiled energy and force evaluation");
        factorized_evaluation_fence_count += 1;
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
        if (execution_graph_generation != 0)
            complete_factorized_prepared_evaluation(execution_graph_generation);
        return;
    }

    compute_A0_streamed(num_nodes, node_types, num_neigh, neigh_types, r);
    if (uses_prepared_execution(streamed_edges))
        capture_standard_r0_output(num_nodes);
    compute_A0_scaled(num_nodes, node_types, num_neigh, neigh_types, r);
    if (use_m0_module())
        compute_M0_module(num_nodes, node_types);
    else
        compute_M0(num_nodes, node_types);
    compute_H1(num_nodes);
    add_H1_first_residual(num_nodes, node_types, true);

    if (single_layer_readout) {
        compute_M1(num_nodes, node_types);
        compute_H2(num_nodes, node_types);
        prepare_model_readouts(num_nodes);
        compute_readouts(num_nodes, node_types, false, false);
        evaluate_model_after_readouts(num_nodes);
        reverse_H2(num_nodes, node_types, false);
        reverse_M1(num_nodes, node_types);
    } else {
        const bool execution_direct_r1 =
            uses_prepared_execution(streamed_edges)
            && use_factorized_direct_inference();
        if (execution_direct_r1)
            release_factorized_stateful_workspace();
        if (execution_direct_r1)
            compute_Phi1_streamed_jit(
                num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
        if (uses_prepared_execution(streamed_edges)
            && !execution_direct_r1) {
            compute_factorized(
                num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
        }
        else if ((!uses_prepared_execution(streamed_edges)
                  || execution_direct_r1)
                 && !use_receiver_local_phi1()
                 && !use_channel_tiled_phi1()) {
            prepare_A1_scale_factors(
                num_nodes, node_types, num_neigh, neigh_types, r);
            compute_A1(num_nodes, !use_factorized_async_inference());
        }
        compute_A1_scaled(num_nodes, node_types, num_neigh, neigh_types, r);
        compute_M1(num_nodes, node_types);
        compute_H2(num_nodes, node_types);

        prepare_model_readouts(num_nodes);
        compute_readouts(num_nodes, node_types, false, false);
        evaluate_model_after_readouts(num_nodes);

        reverse_H2(num_nodes, node_types, false);
        reverse_M1(num_nodes, node_types);
        reverse_A1_scaled(num_nodes, node_types, num_neigh, neigh_types, xyz, r);
        if (uses_prepared_execution(streamed_edges)) {
            if (execution_direct_r1) {
                if (!use_receiver_local_phi1() && !use_channel_tiled_phi1())
                    reverse_A1(
                        num_nodes, !use_factorized_async_inference());
                reverse_factorized_direct(
                    num_nodes, node_types, neigh_indices, neigh_types, xyz, r);
            } else {
                reverse_factorized(
                    num_nodes, node_types, num_neigh, neigh_indices,
                    neigh_types, xyz, r);
            }
        } else {
            reverse_A1(num_nodes);
        }
        if (execution_parameter_gradients_enabled) {
            const auto parameter_start = std::chrono::steady_clock::now();
            compute_factorized_parameter_gradients(
                num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
            execution_parameter_gradients_r1_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-parameter_start).count();
        }
    }

    reverse_H1(num_nodes);
    if (use_m0_module())
        reverse_M0_module(num_nodes, node_types);
    else
        reverse_M0(num_nodes, node_types);
    reverse_A0_scaled(num_nodes, node_types, num_neigh, neigh_types, xyz, r);
    if (uses_prepared_execution(streamed_edges))
        begin_standard_r0_reverse_observation(
            num_nodes, static_cast<int>(neigh_indices.extent(0)));
    reverse_A0_streamed(
        num_nodes, node_types, num_neigh, neigh_types, xyz, r);
    if (uses_prepared_execution(streamed_edges)) {
        finish_standard_r0_reverse_observation();
        if (execution_parameter_gradients_enabled) {
            const auto parameter_start = std::chrono::steady_clock::now();
            compute_standard_r0_parameter_gradients(
                num_nodes, node_types, num_neigh, neigh_types, r);
            execution_parameter_gradients_r0_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-parameter_start).count();
            const auto density_start = std::chrono::steady_clock::now();
            if (A0_scaled)
                compute_execution_density_parameter_gradients(
                    "A0", num_nodes, node_types, num_neigh, neigh_types, r,
                    A0, A0_adj);
            if (A1_scaled)
                compute_execution_density_parameter_gradients(
                    "A1", num_nodes, node_types, num_neigh, neigh_types, r,
                    A1, A1_adj);
            execution_parameter_gradients_density_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-density_start).count();
            execution_parameter_gradients_ready = true;
        }
        before_model_evaluation_fence();
        factorized_execution_space.fence("Execution R1 energy and force evaluation");
        factorized_evaluation_fence_count += 1;
        after_model_evaluation_fence();
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
    }
    finish_model_evaluation(num_nodes);
    if (execution_graph_generation != 0)
        complete_factorized_prepared_evaluation(execution_graph_generation);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_single_layer_tiled(
    const int num_receivers,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*>,
    Kokkos::View<const double*>,
    Kokkos::View<const double*> r)
{
    // The Metal stages run whole edge ranges; a tiled plan would bypass them.
    if (metal_r0_module || metal_r1_module || metal_m0_module || metal_m1_module)
        throw std::runtime_error(
            "Metal execution does not support fixed-workspace tiled plans.");
    if (!single_layer_tiled_plan_active || !single_layer_readout)
        throw std::logic_error(
            "Single-layer tiled execution was entered without an active plan.");
    if (num_receivers > 0 && (single_layer_workspace_active_capacity <= 0
        || single_layer_workspace_arena.data() == nullptr))
        throw std::logic_error(
            "Single-layer tiled workspace was not prepared with the graph.");

    const auto all_node_types = node_types;
    const auto all_num_neigh = num_neigh;
    const auto all_first_neigh = streamed_first_neigh;
    const auto all_node_energies = node_energies;
    const int capacity = single_layer_workspace_active_capacity;
    std::size_t evaluation_batches = 0;
    for (int receiver_begin=0; receiver_begin<num_receivers;
         receiver_begin += capacity) {
        const int receiver_end = std::min(
            num_receivers, receiver_begin+capacity);
        const int receiver_count = receiver_end-receiver_begin;
        const int edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int edge_end = receiver_end == num_receivers
            ? execution_active_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        const auto receiver_rows = Kokkos::make_pair(
            static_cast<std::size_t>(receiver_begin),
            static_cast<std::size_t>(receiver_end));
        const auto batch_node_types = Kokkos::subview(
            all_node_types, receiver_rows);
        const auto batch_num_neigh = Kokkos::subview(
            all_num_neigh, receiver_rows);
        node_energies = Kokkos::subview(all_node_energies, receiver_rows);
        bind_single_layer_tiled_workspace_batch(receiver_count);
        const int edge_count = edge_end-edge_begin;
        const auto batch_neigh_types = Kokkos::subview(
            single_layer_workspace_neigh_types,
            Kokkos::make_pair(
                std::size_t(0), static_cast<std::size_t>(edge_count)));
        const auto batch_r = Kokkos::subview(
            execution_prepared_r,
            Kokkos::make_pair(
                std::size_t(0), static_cast<std::size_t>(edge_count)));
        const auto batch_first_neigh = streamed_first_neigh;
        node_forces = Kokkos::subview(
            node_forces_storage,
            Kokkos::make_pair(
                std::size_t(0), static_cast<std::size_t>(3)*edge_count));
        if (use_compact_edge_geometry())
            single_layer_workspace_xyz = node_forces;
        else
            single_layer_workspace_xyz = Kokkos::subview(
                execution_prepared_xyz,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(3)*edge_count));
        Kokkos::parallel_scan(
            "MACEKokkos::single_layer_tiled_receiver_offsets",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, receiver_count),
            KOKKOS_LAMBDA (
                    const int receiver, int& offset, const bool final) {
                if (final)
                    batch_first_neigh(receiver) = offset;
                offset += batch_num_neigh(receiver);
            });
        prepare_single_layer_tiled_geometry(
            receiver_begin, receiver_count, edge_begin, edge_count);
        const auto batch_xyz = single_layer_workspace_xyz;
        Kokkos::deep_copy(factorized_execution_space, node_forces, 0.0);
        if (has_zbl) {
            if (use_compact_edge_geometry())
                zbl.compute_ZBL(
                    factorized_execution_space,
                    receiver_count, batch_node_types, batch_num_neigh,
                    batch_neigh_types, atomic_numbers, streamed_first_neigh,
                    batch_r,
                    execution_prepared_unit_direction, node_energies,
                    node_forces, 0);
            else
                zbl.compute_ZBL(
                    factorized_execution_space,
                    receiver_count, batch_node_types, batch_num_neigh,
                    batch_neigh_types, atomic_numbers, streamed_first_neigh,
                    batch_r, batch_xyz, node_energies, node_forces, 0);
        }
        compute_Y(
            batch_xyz, batch_r, use_factorized_async_inference(), 0, edge_count);

        compute_A0_streamed(
            receiver_count, batch_node_types, batch_num_neigh,
            batch_neigh_types, batch_r, 0);
        compute_A0_scaled(
            receiver_count, batch_node_types, batch_num_neigh,
            batch_neigh_types, batch_r);
        if (use_m0_module())
            compute_M0_module(receiver_count, batch_node_types);
        else
            compute_M0(receiver_count, batch_node_types);
        compute_H1(receiver_count);
        add_H1_first_residual(receiver_count, batch_node_types, true);
        compute_M1(receiver_count, batch_node_types);
        compute_H2(receiver_count, batch_node_types);
        compute_readouts(receiver_count, batch_node_types, false, false);
        reverse_H2(receiver_count, batch_node_types, false);
        reverse_M1(receiver_count, batch_node_types);
        reverse_H1(receiver_count);
        if (use_m0_module())
            reverse_M0_module(receiver_count, batch_node_types);
        else
            reverse_M0(receiver_count, batch_node_types);
        reverse_A0_scaled(
            receiver_count, batch_node_types, batch_num_neigh,
            batch_neigh_types, batch_xyz, batch_r);
        reverse_A0_streamed(
            receiver_count, batch_node_types, batch_num_neigh,
            batch_neigh_types, batch_xyz, batch_r,
            receiver_begin, 0, edge_count);
        accumulate_single_layer_tiled_outputs(
            receiver_begin, receiver_count, edge_begin, edge_count);
        evaluation_batches += 1;
    }
    streamed_first_neigh = all_first_neigh;
    node_energies = all_node_energies;
    single_layer_workspace_batches += evaluation_batches;
    single_layer_tiled_evaluations += 1;
    single_layer_tiled_outputs_ready = true;
}

template <typename Precision>
void MACEKokkos<Precision>::compute_dual_layer_tiled(
    const int num_receivers,
    Kokkos::View<const int*>,
    Kokkos::View<const int*>,
    Kokkos::View<const int*>,
    Kokkos::View<const double*>,
    Kokkos::View<const double*>)
{
    if (!dual_layer_tiled_plan_active || single_layer_readout)
        throw std::logic_error(
            "Dual-layer tiled execution was entered without an active plan.");
    if ((num_receivers > 0 && (dual_layer_workspace_active_capacity <= 0
            || dual_layer_workspace_arena.data() == nullptr))
        || dual_layer_graph_h1.extent_int(0) < execution_prepared_num_feature_nodes
        || dual_layer_graph_h1_adjoint.extent_int(0)
            < execution_prepared_num_feature_nodes)
        throw std::logic_error(
            "Dual-layer tiled workspace was not prepared with the graph.");
    Kokkos::deep_copy(
        factorized_execution_space, dual_layer_graph_h1_adjoint, Precision(0));
    compute_dual_layer_tiled_phase1(num_receivers);
    compute_dual_layer_tiled_phase2(num_receivers);
    compute_dual_layer_tiled_phase3(num_receivers);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_dual_layer_tiled_phase1(
    const int num_receivers)
{
    compute_dual_layer_tiled_phase(num_receivers, 1);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_dual_layer_tiled_phase2(
    const int num_receivers)
{
    compute_dual_layer_tiled_phase(num_receivers, 2);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_dual_layer_tiled_phase3(
    const int num_receivers)
{
    compute_dual_layer_tiled_phase(num_receivers, 3);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_dual_layer_tiled_phase(
    const int num_receivers, const int phase)
{
    // The Metal stages run whole edge ranges; a tiled plan would bypass them.
    if (metal_r0_module || metal_r1_module || metal_m0_module || metal_m1_module)
        throw std::runtime_error(
            "Metal execution does not support fixed-workspace tiled plans.");
    if (!dual_layer_tiled_plan_active || single_layer_readout
        || phase < 1 || phase > 3)
        throw std::logic_error("Invalid dual-layer tiled evaluation phase.");
    if (h1_affine_v4()
        && (h1_affine_graph_M0_scalar.extent_int(0)
                < execution_prepared_num_feature_nodes
            || h1_affine_graph_M0_direct_adj.extent_int(0)
                < execution_prepared_num_feature_nodes
            || h1_affine_M0_scalar.extent_int(0)
                < dual_layer_workspace_active_capacity
            || h1_affine_M0_direct_adj.extent_int(0)
                < dual_layer_workspace_active_capacity))
        throw std::logic_error(
            "Dual-layer tiled format-4 affine state was not prepared with the graph.");
    const auto all_node_types =
        Kokkos::View<const int*>(execution_prepared_node_types);
    const auto all_num_neigh =
        Kokkos::View<const int*>(execution_prepared_num_neigh);
    const auto all_node_energies = Kokkos::subview(
        node_energies_storage,
        Kokkos::make_pair(
            std::size_t(0), static_cast<std::size_t>(num_receivers)));
    const auto receiver_features = execution_prepared_receiver_feature_indices;
    const bool identity_receiver_features = receiver_features.extent(0) == 0;
    // Identity-mapped receivers can use their graph H1 rows directly.
    const bool graph_rows = execution_receiver_feature_rows_identity;
    const int capacity = dual_layer_workspace_active_capacity;
    const int num_tiles = num_receivers == 0 ? 0
        : num_receivers/capacity+(num_receivers%capacity != 0);
    std::size_t evaluation_batches = 0;

    const auto tile_bounds = [&] (const int tile) {
        const int receiver_begin = tile*capacity;
        const int receiver_end = std::min(
            num_receivers, receiver_begin+capacity);
        const int edge_begin = execution_receiver_offsets_host.at(
            static_cast<std::size_t>(receiver_begin));
        const int edge_end = receiver_end == num_receivers
            ? execution_active_edges
            : execution_receiver_offsets_host.at(
                static_cast<std::size_t>(receiver_end));
        return std::array<int,4>{
            receiver_begin, receiver_end, edge_begin, edge_end};
    };
    const auto prepare_tile = [&] (
        const int receiver_begin,
        const int receiver_end,
        const int edge_begin,
        const int edge_end) {
        const int receiver_count = receiver_end-receiver_begin;
        const int edge_count = edge_end-edge_begin;
        const auto receiver_rows = Kokkos::make_pair(
            static_cast<std::size_t>(receiver_begin),
            static_cast<std::size_t>(receiver_end));
        const auto local_edge_rows = Kokkos::make_pair(
            std::size_t(0), static_cast<std::size_t>(edge_count));
        const auto batch_node_types = Kokkos::subview(
            all_node_types, receiver_rows);
        const auto batch_num_neigh = Kokkos::subview(
            all_num_neigh, receiver_rows);
        const auto batch_neigh_indices = Kokkos::subview(
            execution_prepared_neigh_indices,
            Kokkos::make_pair(
                static_cast<std::size_t>(edge_begin),
                static_cast<std::size_t>(edge_end)));
        const auto batch_neigh_types = Kokkos::subview(
            dual_layer_workspace_neigh_types, local_edge_rows);
        const auto batch_r = Kokkos::subview(
            execution_prepared_r, local_edge_rows);
        node_energies = Kokkos::subview(all_node_energies, receiver_rows);
        node_forces = Kokkos::subview(
            node_forces_storage,
            Kokkos::make_pair(
                std::size_t(0), static_cast<std::size_t>(3)*edge_count));
        if (use_compact_edge_geometry())
            single_layer_workspace_xyz = node_forces;
        else
            single_layer_workspace_xyz = Kokkos::subview(
                execution_prepared_xyz,
                Kokkos::make_pair(
                    std::size_t(0), static_cast<std::size_t>(3)*edge_count));
        const auto first_neigh = streamed_first_neigh;
        Kokkos::parallel_scan(
            "MACEKokkos::dual_layer_tiled_receiver_offsets",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, receiver_count),
            KOKKOS_LAMBDA (
                    const int receiver, int& offset, const bool final) {
                if (final)
                    first_neigh(receiver) = offset;
                offset += batch_num_neigh(receiver);
            });
        prepare_single_layer_tiled_geometry(
            receiver_begin, receiver_count, edge_begin, edge_count);
        return std::tuple{
            batch_node_types, batch_num_neigh, batch_neigh_indices,
            batch_neigh_types, batch_r};
    };

    for (int tile=0; tile<num_tiles; ++tile) {
        const auto [receiver_begin, receiver_end, edge_begin, edge_end] =
            tile_bounds(tile);
        const int receiver_count = receiver_end-receiver_begin;
        const int edge_count = edge_end-edge_begin;
        if (phase == 1)
            bind_dual_layer_phase1_workspace(receiver_begin, receiver_count);
        else if (phase == 2)
            bind_dual_layer_phase2_workspace(receiver_begin, receiver_count);
        else
            bind_dual_layer_phase3_workspace(receiver_begin, receiver_count);
        if (graph_rows) {
            const auto rows = Kokkos::make_pair(
                static_cast<std::size_t>(receiver_begin),
                static_cast<std::size_t>(receiver_end));
            const auto adjoint_rows = Kokkos::subview(
                dual_layer_graph_h1_adjoint, rows, Kokkos::ALL, Kokkos::ALL);
            // Phase 3 binds H1 and its adjoint to one slot, as its workspace bind does.
            H1 = phase == 3 ? adjoint_rows : Kokkos::subview(
                dual_layer_graph_h1, rows, Kokkos::ALL, Kokkos::ALL);
            H1_adj = adjoint_rows;
        }
        auto [batch_node_types, batch_num_neigh, batch_neigh_indices,
              batch_neigh_types, batch_r] = prepare_tile(
                  receiver_begin, receiver_end, edge_begin, edge_end);
        const auto batch_xyz = single_layer_workspace_xyz;
        if (phase != 1 || has_zbl)
            Kokkos::deep_copy(factorized_execution_space, node_forces, 0.0);
        if (phase == 1) {
            if (has_zbl) {
                if (use_compact_edge_geometry())
                    zbl.compute_ZBL(
                        factorized_execution_space,
                        receiver_count, batch_node_types, batch_num_neigh,
                        batch_neigh_types, atomic_numbers, streamed_first_neigh,
                        batch_r, execution_prepared_unit_direction,
                        node_energies, node_forces, 0);
                else
                    zbl.compute_ZBL(
                        factorized_execution_space,
                        receiver_count, batch_node_types, batch_num_neigh,
                        batch_neigh_types, atomic_numbers, streamed_first_neigh,
                        batch_r, batch_xyz, node_energies, node_forces, 0);
            }
            compute_Y(batch_xyz, batch_r, true, 0, edge_count);
            compute_A0_streamed(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_r, 0);
            compute_A0_scaled(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_r);
            if (use_m0_module())
                compute_M0_module(receiver_count, batch_node_types);
            else
                compute_M0(receiver_count, batch_node_types);
            compute_H1(receiver_count);
            add_H1_first_residual(receiver_count, batch_node_types, true);
            compute_readout_1(receiver_count, batch_node_types, true);
            const auto tile_h1 = H1;
            const auto tile_h1_adjoint = H1_adj;
            const auto graph_h1 = dual_layer_graph_h1;
            const auto graph_h1_adjoint = dual_layer_graph_h1_adjoint;
            if (!graph_rows) {
                Kokkos::parallel_for(
                    "MACEKokkos::scatter_dual_layer_phase1_state",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<3>>(
                        factorized_execution_space, {0,0,0},
                        {receiver_count,num_LM,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int LM, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        graph_h1(feature,LM,k) = tile_h1(receiver,LM,k);
                        graph_h1_adjoint(feature,LM,k) =
                            tile_h1_adjoint(receiver,LM,k);
                    });
            }
            if (h1_affine_v4()) {
                const auto tile_m0 = h1_affine_M0_scalar;
                const auto graph_m0 = h1_affine_graph_M0_scalar;
                Kokkos::parallel_for(
                    "MACEKokkos::scatter_dual_layer_phase1_m0_composite",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<2>>(
                        factorized_execution_space, {0,0},
                        {receiver_count,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        graph_m0(feature,k) = tile_m0(receiver,0,k);
                    });
                complete_device_stage(
                    "MACEKokkos::scatter_dual_layer_phase1_m0_composite");
            }
        } else if (phase == 2) {
            const auto tile_h1 = H1;
            const auto tile_h1_adjoint = H1_adj;
            const auto graph_h1 = dual_layer_graph_h1;
            const auto graph_h1_adjoint = dual_layer_graph_h1_adjoint;
            if (!graph_rows) {
                Kokkos::parallel_for(
                    "MACEKokkos::gather_dual_layer_phase2_state",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<3>>(
                        factorized_execution_space, {0,0,0},
                        {receiver_count,num_LM,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int LM, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        tile_h1(receiver,LM,k) = graph_h1(feature,LM,k);
                        tile_h1_adjoint(receiver,LM,k) =
                            graph_h1_adjoint(feature,LM,k);
                    });
            }
            compute_Y(batch_xyz, batch_r, true, 0, edge_count);
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            compute_Phi1_streamed_jit(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_indices, batch_neigh_types, batch_r);
            H1 = tile_h1;
            H1_adj = tile_h1_adjoint;
            compute_A1_scaled(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_r);
            compute_M1(receiver_count, batch_node_types);
            if (h1_affine_v4()) {
                const auto tile_m0 = h1_affine_M0_scalar;
                const auto graph_m0 = h1_affine_graph_M0_scalar;
                // reverse_H2 adds to the direct M0 adjoint of the tile rows,
                // which still hold the previous tile's: clear them per tile.
                const auto tile_direct = h1_affine_M0_direct_adj;
                Kokkos::parallel_for(
                    "MACEKokkos::gather_dual_layer_phase2_m0_composite",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<2>>(
                        factorized_execution_space, {0,0},
                        {receiver_count,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        tile_m0(receiver,0,k) = graph_m0(feature,k);
                        tile_direct(receiver,k) = 0.0;
                    });
                complete_device_stage(
                    "MACEKokkos::gather_dual_layer_phase2_m0_composite");
            }
            compute_H2(receiver_count, batch_node_types);
            compute_readout_2(receiver_count);
            reverse_H2(receiver_count, batch_node_types, false);
            if (h1_affine_v4()) {
                const auto tile_direct = h1_affine_M0_direct_adj;
                const auto graph_direct = h1_affine_graph_M0_direct_adj;
                Kokkos::parallel_for(
                    "MACEKokkos::scatter_dual_layer_phase2_m0_composite_adjoint",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<2>>(
                        factorized_execution_space, {0,0},
                        {receiver_count,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        graph_direct(feature,k) = tile_direct(receiver,k);
                    });
                complete_device_stage(
                    "MACEKokkos::scatter_dual_layer_phase2_m0_composite_adjoint");
            }
            reverse_M1(receiver_count, batch_node_types);
            reverse_A1_scaled(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_xyz, batch_r);
            if (!graph_rows) {
                Kokkos::parallel_for(
                    "MACEKokkos::scatter_dual_layer_phase2_receiver_adjoint",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<3>>(
                        factorized_execution_space, {0,0,0},
                        {receiver_count,num_LM,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int LM, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        graph_h1_adjoint(feature,LM,k) =
                            tile_h1_adjoint(receiver,LM,k);
                    });
            }
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            dual_layer_active_tile = tile;
            dual_layer_active_segment_begin =
                dual_layer_tile_segment_offsets_host.at(
                    static_cast<std::size_t>(tile));
            dual_layer_active_segment_count =
                dual_layer_tile_segment_offsets_host.at(
                    static_cast<std::size_t>(tile+1))
                -dual_layer_active_segment_begin;
            reverse_factorized_direct(
                receiver_count, batch_node_types, batch_neigh_indices,
                batch_neigh_types, batch_xyz, batch_r);
        } else {
            const auto tile_h1_adjoint = H1_adj;
            const auto graph_h1_adjoint = dual_layer_graph_h1_adjoint;
            if (!graph_rows) {
                Kokkos::parallel_for(
                    "MACEKokkos::gather_dual_layer_phase3_adjoint",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<3>>(
                        factorized_execution_space, {0,0,0},
                        {receiver_count,num_LM,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int LM, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        tile_h1_adjoint(receiver,LM,k) =
                            graph_h1_adjoint(feature,LM,k);
                    });
            }
            compute_Y(batch_xyz, batch_r, true, 0, edge_count);
            compute_A0_streamed(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_r, 0);
            compute_A0_scaled(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_r);
            if (h1_affine_v4()) {
                const auto tile_direct = h1_affine_M0_direct_adj;
                const auto graph_direct = h1_affine_graph_M0_direct_adj;
                Kokkos::parallel_for(
                    "MACEKokkos::gather_dual_layer_phase3_m0_composite_adjoint",
                    Kokkos::MDRangePolicy<decltype(factorized_execution_space),
                        Kokkos::Rank<2>>(
                        factorized_execution_space, {0,0},
                        {receiver_count,num_channels}),
                    KOKKOS_LAMBDA (const int receiver, const int k) {
                        const int global_receiver = receiver_begin+receiver;
                        const int feature = identity_receiver_features
                            ? global_receiver : receiver_features(global_receiver);
                        tile_direct(receiver,k) = graph_direct(feature,k);
                    });
                complete_device_stage(
                    "MACEKokkos::gather_dual_layer_phase3_m0_composite_adjoint");
                h1_affine_direct_rows = receiver_count;
            }
            reverse_H1(receiver_count);
            if (use_m0_module())
                reverse_M0_module(receiver_count, batch_node_types);
            else
                reverse_M0(receiver_count, batch_node_types);
            reverse_A0_scaled(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_xyz, batch_r);
            reverse_A0_streamed(
                receiver_count, batch_node_types, batch_num_neigh,
                batch_neigh_types, batch_xyz, batch_r,
                receiver_begin, 0, edge_count);
        }
        // Phase 1 writes edge forces through ZBL only.
        if (phase != 1 || has_zbl)
            accumulate_single_layer_tiled_outputs(
                receiver_begin, receiver_count, edge_begin, edge_count);
        evaluation_batches += 1;
    }

    streamed_first_neigh = {};
    node_energies = all_node_energies;
    H1 = dual_layer_graph_h1;
    H1_adj = dual_layer_graph_h1_adjoint;
    dual_layer_workspace_batches += evaluation_batches;
    if (phase == 3) {
        dual_layer_tiled_evaluations += 1;
        single_layer_tiled_outputs_ready = true;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::accumulate_single_layer_tiled_outputs(
    const int receiver_begin,
    const int receiver_count,
    const int edge_begin,
    const int edge_count)
{
    if (receiver_begin < 0 || receiver_count <= 0
        || receiver_begin+receiver_count
            > static_cast<int>(execution_prepared_node_types.extent(0))
        || edge_begin < 0 || edge_count < 0
        || static_cast<std::size_t>(edge_begin)
                +static_cast<std::size_t>(edge_count)
            > execution_prepared_neigh_indices.extent(0)
        || node_forces.extent(0) < static_cast<std::size_t>(3)*edge_count)
        throw std::invalid_argument(
            "Single-layer tiled output accumulation has invalid edge bounds.");
    const auto sources = execution_prepared_neigh_indices;
    const auto receiver_features =
        execution_prepared_receiver_feature_indices;
    const bool identity_receiver_features = receiver_features.extent(0) == 0;
    const auto num_neigh = execution_prepared_num_neigh;
    const auto first_neigh = streamed_first_neigh;
    const auto directed_forces = node_forces;
    const auto reduced_forces = atom_forces;
    using team_policy = Kokkos::TeamPolicy<
        decltype(factorized_execution_space)>;
    using member_type = typename team_policy::member_type;
    Kokkos::parallel_for(
        "MACEKokkos::accumulate_single_layer_atom_forces",
        team_policy(factorized_execution_space, receiver_count, Kokkos::AUTO),
        KOKKOS_LAMBDA (const member_type& team) {
            const int local_receiver = team.league_rank();
            const int receiver = receiver_begin+local_receiver;
            const int receiver_feature = identity_receiver_features
                ? receiver : receiver_features(receiver);
            const int local_edge_begin = first_neigh(local_receiver);
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, num_neigh(receiver)),
                [=] (const int neighbor) {
                    const int local_edge = local_edge_begin+neighbor;
                    const int edge = edge_begin+local_edge;
                    const int source = sources(edge);
                    for (int component=0; component<3; ++component) {
                        const double force =
                            directed_forces(3*local_edge+component);
                        Kokkos::atomic_add(
                            &reduced_forces(3*source+component), force);
                        Kokkos::atomic_add(
                            &reduced_forces(3*receiver_feature+component), -force);
                    }
                });
        });

    if (!tiled_virial_accumulated)
        return;
    if (stress_tensor.extent(0) != 9)
        Kokkos::realloc(stress_tensor, 9);
    const auto batch_virial = stress_tensor;
    const auto virial = dual_layer_tiled_plan_active
        ? dual_layer_workspace_virial : single_layer_workspace_virial;
    const bool compact = use_compact_edge_geometry();
    const auto direction = execution_prepared_unit_direction;
    const auto radius = execution_prepared_r;
    const auto coordinates = single_layer_workspace_xyz;
    for (int component=0; component<9; ++component) {
        const int force_component = component/3;
        const int vector_component = component%3;
        Kokkos::parallel_reduce(
            "MACEKokkos::reduce_single_layer_batch_virial",
            Kokkos::RangePolicy<decltype(factorized_execution_space)>(
                factorized_execution_space, 0, edge_count),
            KOKKOS_LAMBDA (const int local_edge, double& value) {
                const double displacement = compact
                    ? radius(local_edge)*static_cast<double>(
                        direction(3*local_edge+vector_component))
                    : coordinates(3*local_edge+vector_component);
                value -= directed_forces(3*local_edge+force_component)
                    *displacement;
            },
            Kokkos::subview(batch_virial, component));
    }
    Kokkos::parallel_for(
        "MACEKokkos::accumulate_single_layer_batch_virial",
        Kokkos::RangePolicy<decltype(factorized_execution_space)>(
            factorized_execution_space, 0, 9),
        KOKKOS_LAMBDA (const int component) {
            virial(component) += batch_virial(component);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::compute_node_energies_forces_field(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> electric_field,
    const std::uint64_t execution_graph_generation)
{
    require_whole_module_graph();
    const auto evaluation_start = std::chrono::steady_clock::now();
    if (!has_field_coupling)
        throw std::invalid_argument("MACEKokkos::compute_node_energies_forces_field requires field coupling.");
    if (alchemical_weights_active())
        throw std::invalid_argument(
            "Whole-module field evaluation does not support alchemical coefficients; "
            "use the staged MACEField route.");
    if (direct_foundation_pipeline_enabled && execution_graph_generation == 0)
        throw std::invalid_argument(
            "direct_foundation_pipeline requires a nonzero prepared graph token.");
    const bool pipeline_positions_geometry = direct_foundation_pipeline_enabled
        && foundation_pipeline_positions_geometry_generation != 0
        && foundation_pipeline_positions_geometry_generation
            == factorized_prepared_graph_generation;
    if (execution_graph_generation != 0) {
        if (!uses_prepared_execution(streamed_edges))
            throw std::invalid_argument(
                "An execution graph token requires streamed_edges='direct'.");
        if (execution_graph_generation != factorized_prepared_graph_generation
            || factorized_schedule_dirty)
            throw std::invalid_argument(
                "Execution R1 graph token is stale; prepare the graph again.");
        const std::size_t graph_edges =
            execution_prepared_neigh_indices.extent(0);
        const bool invalid_radius_extent = single_layer_tiled_plan_active
            ? r.extent(0) < static_cast<std::size_t>(
                single_layer_workspace_active_edge_capacity)
            : r.extent(0) != graph_edges;
        if (num_nodes != static_cast<int>(execution_prepared_node_types.extent(0))
            || invalid_radius_extent
            || (!use_compact_edge_geometry()
                && xyz.extent(0) < 3*graph_edges))
            throw std::invalid_argument(
                "Execution R1 prepared coordinates do not match the graph extents.");
        node_types = execution_prepared_node_types;
        num_neigh = execution_prepared_num_neigh;
        neigh_indices = execution_prepared_neigh_indices;
        neigh_types = execution_prepared_neigh_types;
        factorized_prepared_evaluation_count += 1;
        factorized_topology_validation_skip_count += 1;
    } else if (uses_prepared_execution(streamed_edges)) {
        factorized_fallback_evaluation_count += 1;
    }
    if (direct_foundation_pipeline_enabled
        && !foundation_pipeline_admitted(
            num_nodes, static_cast<int>(neigh_indices.extent(0)),
            node_types, num_neigh, neigh_indices, neigh_types, xyz, r))
        throw std::runtime_error(
            "direct_foundation_pipeline was requested but the complete prepared graph is not admitted.");

    validate_graph_cardinality(
        static_cast<std::size_t>(num_nodes),
        execution_graph_generation == 0
            ? static_cast<std::size_t>(num_nodes)
            : static_cast<std::size_t>(execution_prepared_num_feature_nodes),
        neigh_indices.extent(0));

    prepare_mh0_state_policy_views();
    begin_factorized_production_evaluation();
    const std::size_t directed_force_extent = 3*r.extent(0);
    if (execution_graph_generation != 0
        && uses_prepared_execution(streamed_edges)) {
        ensure_execution_result_capacity(
            num_nodes, execution_prepared_num_feature_nodes,
            static_cast<int>(r.extent(0)));
    } else {
        if (node_energies_storage.data() != nullptr
            || node_forces_storage.data() != nullptr) {
            Kokkos::fence("Release prepared execution result capacity");
            node_energies = {};
            node_forces = {};
            node_energies_storage = {};
            node_forces_storage = {};
        }
        if (node_energies.size() != num_nodes)
            Kokkos::realloc(node_energies, num_nodes);
        if (node_forces.size() != directed_force_extent)
            Kokkos::realloc(node_forces, directed_force_extent);
    }
    if (uses_prepared_execution(streamed_edges)) {
        Kokkos::deep_copy(factorized_execution_space, node_energies, 0.0);
        Kokkos::deep_copy(factorized_execution_space, node_forces, 0.0);
    } else {
        Kokkos::deep_copy(node_energies, 0.0);
        Kokkos::deep_copy(node_forces, 0.0);
    }
    begin_execution_parameter_gradients();

    if (uses_prepared_execution(streamed_edges)
        && execution_graph_generation == 0) {
        prepare_factorized_schedule(
            num_nodes, static_cast<int>(neigh_indices.extent(0)),
            num_neigh, neigh_indices);
    }
    if (direct_foundation_pipeline_enabled) {
        // Same shared prologue as the field-free staged route, then the
        // nine-stage bundle with field-coupled H1 legs.
        foundation_pipeline_begin(
            num_nodes, xyz, r, pipeline_positions_geometry);
        if (uses_prepared_execution(streamed_edges))
            begin_factorized_observation(
                num_nodes, static_cast<int>(neigh_indices.extent(0)));
        execute_foundation_pipeline(num_nodes, electric_field);
        factorized_evaluation_fence_count += 1;
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
        if (execution_graph_generation != 0)
            complete_factorized_prepared_evaluation(
                execution_graph_generation);
        return;
    }
    if (has_zbl) {
        if (use_compact_edge_geometry())
            zbl.compute_ZBL(
                factorized_execution_space,
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r,
                execution_prepared_unit_direction, node_energies, node_forces);
        else if (use_factorized_async_inference())
            zbl.compute_ZBL(
                factorized_execution_space,
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r, xyz,
                node_energies, node_forces);
        else
            zbl.compute_ZBL(
                num_nodes, node_types, num_neigh, neigh_types,
                atomic_numbers, r, xyz, node_energies, node_forces);
    }
    if (uses_prepared_execution(streamed_edges))
        begin_factorized_observation(
            num_nodes, static_cast<int>(neigh_indices.extent(0)));
    compute_Y(xyz, r, use_factorized_async_inference());

    compute_A0_streamed(num_nodes, node_types, num_neigh, neigh_types, r);
    if (uses_prepared_execution(streamed_edges))
        capture_standard_r0_output(num_nodes);
    compute_A0_scaled(num_nodes, node_types, num_neigh, neigh_types, r);
    if (use_m0_module())
        compute_M0_module(num_nodes, node_types);
    else
        compute_M0(num_nodes, node_types);
    compute_H1_product(num_nodes);
    add_H1_first_residual(num_nodes, node_types, false);
    compute_field_H1(num_nodes, electric_field);
    compute_H1_linear_up(num_nodes);

    const bool execution_direct_r1 =
        uses_prepared_execution(streamed_edges)
        && use_factorized_direct_inference();
    if (execution_direct_r1)
        release_factorized_stateful_workspace();
    if (execution_direct_r1)
        compute_Phi1_streamed_jit(
            num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
    if (uses_prepared_execution(streamed_edges)
        && !execution_direct_r1) {
        compute_factorized(
            num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
    }
    else if ((!uses_prepared_execution(streamed_edges)
              || execution_direct_r1)
             && !use_receiver_local_phi1()
             && !use_channel_tiled_phi1()) {
        prepare_A1_scale_factors(
            num_nodes, node_types, num_neigh, neigh_types, r);
        compute_A1(num_nodes);
    }
    compute_A1_scaled(num_nodes, node_types, num_neigh, neigh_types, r);
    compute_M1(num_nodes, node_types);
    compute_H2(num_nodes, node_types);

    compute_readouts(num_nodes, node_types);

    reverse_H2(num_nodes, node_types, false);
    reverse_M1(num_nodes, node_types);
    reverse_A1_scaled(num_nodes, node_types, num_neigh, neigh_types, xyz, r);
    if (uses_prepared_execution(streamed_edges)) {
        if (execution_direct_r1) {
            if (!use_receiver_local_phi1() && !use_channel_tiled_phi1())
                reverse_A1(num_nodes, false);
            reverse_factorized_direct(
                num_nodes, node_types, neigh_indices, neigh_types, xyz, r);
        } else {
            reverse_factorized(
                num_nodes, node_types, num_neigh, neigh_indices,
                neigh_types, xyz, r);
        }
    } else {
        reverse_A1(num_nodes);
    }
    if (execution_parameter_gradients_enabled) {
        const auto parameter_start = std::chrono::steady_clock::now();
        compute_factorized_parameter_gradients(
            num_nodes, node_types, num_neigh, neigh_indices, neigh_types, r);
        execution_parameter_gradients_r1_ms =
            std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-parameter_start).count();
    }
    reverse_H1_linear_up(num_nodes);
    reverse_field_H1(num_nodes, electric_field);
    reverse_H1_product(num_nodes);
    if (use_m0_module())
        reverse_M0_module(num_nodes, node_types);
    else
        reverse_M0(num_nodes, node_types);
    reverse_A0_scaled(num_nodes, node_types, num_neigh, neigh_types, xyz, r);
    if (uses_prepared_execution(streamed_edges))
        begin_standard_r0_reverse_observation(
            num_nodes, static_cast<int>(neigh_indices.extent(0)));
    reverse_A0_streamed(
        num_nodes, node_types, num_neigh, neigh_types, xyz, r);
    if (uses_prepared_execution(streamed_edges)) {
        finish_standard_r0_reverse_observation();
        if (execution_parameter_gradients_enabled) {
            const auto parameter_start = std::chrono::steady_clock::now();
            compute_standard_r0_parameter_gradients(
                num_nodes, node_types, num_neigh, neigh_types, r);
            execution_parameter_gradients_r0_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-parameter_start).count();
            const auto density_start = std::chrono::steady_clock::now();
            if (A0_scaled)
                compute_execution_density_parameter_gradients(
                    "A0", num_nodes, node_types, num_neigh, neigh_types, r,
                    A0, A0_adj);
            if (A1_scaled)
                compute_execution_density_parameter_gradients(
                    "A1", num_nodes, node_types, num_neigh, neigh_types, r,
                    A1, A1_adj);
            execution_parameter_gradients_density_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-density_start).count();
            execution_parameter_gradients_ready = true;
        }
        factorized_execution_space.fence("Execution R1 field evaluation");
        factorized_evaluation_fence_count += 1;
        factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-evaluation_start).count();
    }
    if (execution_graph_generation != 0)
        complete_factorized_prepared_evaluation(execution_graph_generation);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_factorized_single_layer_distributed_evaluation(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const std::uint64_t execution_graph_generation)
{
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (!single_layer_readout || has_field_coupling)
        throw std::invalid_argument(
            "Complete distributed evaluation requires a standard single-layer model.");
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "A factorized distributed evaluation is already active.");
    if (execution_graph_generation == 0
        || execution_graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty
        || num_receivers
            != static_cast<int>(execution_prepared_node_types.extent(0))
        || num_feature_nodes != execution_prepared_num_feature_nodes
        || r.extent(0) != execution_prepared_neigh_indices.extent(0)
        || xyz.extent(0) != 3*execution_prepared_neigh_indices.extent(0))
        throw std::invalid_argument(
            "Single-layer distributed graph or geometry extents are inconsistent.");

    if (!single_layer_tiled_plan_active) {
        compute_node_energies_forces(
            num_receivers,
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            xyz, r, execution_graph_generation);
        return;
    }
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_geometry_invalid, 0);
    single_layer_explicit_xyz_device = xyz;
    single_layer_explicit_r_device = r;
    compact_edge_geometry_active =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    try {
        compute_node_energies_forces(
            num_receivers,
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            xyz, r, execution_graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        single_layer_explicit_xyz_device = {};
        single_layer_explicit_r_device = {};
        throw;
    }
    compact_edge_geometry_active = false;
    single_layer_explicit_xyz_device = {};
    single_layer_explicit_r_device = {};
    validate_prepared_factorized_positions_geometry();
}

template <typename Precision>
void MACEKokkos<Precision>::
compute_factorized_single_layer_distributed_positions_evaluation(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const double*> positions,
    const std::uint64_t execution_graph_generation)
{
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (!single_layer_readout || has_field_coupling
        || !single_layer_tiled_plan_active)
        throw std::invalid_argument(
            "Distributed position evaluation requires a tiled standard "
            "single-layer model.");
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "A factorized distributed evaluation is already active.");
    if (execution_graph_generation == 0
        || execution_graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty
        || num_receivers
            != static_cast<int>(execution_prepared_node_types.extent(0))
        || num_feature_nodes != execution_prepared_num_feature_nodes
        || positions.extent(0)
            != std::size_t(3)*static_cast<std::size_t>(num_feature_nodes))
        throw std::invalid_argument(
            "Single-layer distributed graph or position extents are inconsistent.");
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_geometry_invalid, 0);
    const auto workspace_r = Kokkos::subview(
        execution_prepared_r,
        Kokkos::make_pair(
            std::size_t(0), static_cast<std::size_t>(
                single_layer_workspace_active_edge_capacity)));
    single_layer_explicit_feature_positions_device = positions;
    compact_edge_geometry_active =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    try {
        compute_node_energies_forces(
            num_receivers,
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const int*>(), Kokkos::View<const int*>(),
            Kokkos::View<const double*>(), workspace_r,
            execution_graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        single_layer_explicit_feature_positions_device = {};
        throw;
    }
    compact_edge_geometry_active = false;
    single_layer_explicit_feature_positions_device = {};
    validate_prepared_factorized_positions_geometry();
}

template <typename Precision>
void MACEKokkos<Precision>::begin_factorized_distributed_positions_evaluation(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const double*> positions,
    const std::uint64_t execution_graph_generation)
{
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (!dual_layer_tiled_plan_active || single_layer_readout
        || has_field_coupling)
        throw std::invalid_argument(
            "Distributed position prefix requires a tiled standard "
            "dual-layer model.");
    if (positions.extent(0)
        != std::size_t(3)*static_cast<std::size_t>(num_feature_nodes))
        throw std::invalid_argument(
            "Dual-layer distributed position extents are inconsistent.");
    if (execution_prepared_geometry_invalid.extent(0) != 1) {
        execution_prepared_geometry_invalid = Kokkos::View<int*>(
            "Execution prepared geometry invalid", 1);
        factorized_geometry_state_allocation_count += 1;
    }
    Kokkos::deep_copy(
        factorized_execution_space, execution_prepared_geometry_invalid, 0);
    const auto workspace_r = Kokkos::subview(
        execution_prepared_r,
        Kokkos::make_pair(
            std::size_t(0), static_cast<std::size_t>(
                dual_layer_workspace_active_edge_capacity)));
    single_layer_explicit_feature_positions_device = positions;
    compact_edge_geometry_active =
        edge_geometry_policy == EdgeGeometryPolicy::unit_f32_radius_f64;
    try {
        begin_factorized_distributed_evaluation(
            num_receivers, num_feature_nodes,
            Kokkos::View<const double*>(), workspace_r,
            execution_graph_generation);
    } catch (...) {
        compact_edge_geometry_active = false;
        single_layer_explicit_feature_positions_device = {};
        throw;
    }
}

template <typename Precision>
void MACEKokkos<Precision>::begin_factorized_distributed_evaluation(
    const int num_receivers,
    const int num_feature_nodes,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const std::uint64_t execution_graph_generation)
{
    validate_model_capability(MACEModelCapability::distributed_prepared);
    if (alchemical_weights_active())
        throw std::invalid_argument(
            "Alchemical coefficients do not support distributed evaluation.");
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (factorized_distributed_phase != FactorizedDistributedPhase::idle)
        throw std::logic_error(
            "A factorized distributed evaluation is already active.");
    if (!uses_prepared_execution(streamed_edges))
        throw std::invalid_argument(
            "Distributed prepared evaluation requires streamed_edges='direct'.");
    if (execution_graph_generation == 0
        || execution_graph_generation != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::invalid_argument(
            "Distributed factorized evaluation received a stale graph token.");
    const bool dual_tiled = dual_layer_tiled_plan_active;
    const bool invalid_radius_extent = dual_tiled
        ? r.extent(0) < static_cast<std::size_t>(
            dual_layer_workspace_active_edge_capacity)
        : r.extent(0) != execution_prepared_neigh_indices.extent(0);
    if (num_receivers < 0 || num_feature_nodes < num_receivers
        || num_receivers != static_cast<int>(execution_prepared_node_types.extent(0))
        || num_feature_nodes != execution_prepared_num_feature_nodes
        || num_receivers != execution_schedule_num_nodes
        || num_feature_nodes != execution_schedule_num_feature_nodes
        || invalid_radius_extent
        || (!dual_tiled && !use_compact_edge_geometry()
            && xyz.extent(0) < 3*execution_prepared_neigh_indices.extent(0)))
        throw std::invalid_argument(
            "Distributed factorized graph or geometry extents are inconsistent.");
    if (execution_parameter_gradients_enabled
        && num_feature_nodes != num_receivers)
        throw std::invalid_argument(
            "Distributed factorized parameter gradients are not supported.");
    validate_graph_cardinality(
        static_cast<std::size_t>(num_receivers),
        static_cast<std::size_t>(num_feature_nodes),
        execution_prepared_neigh_indices.extent(0));

    if (dual_tiled) {
        try {
            prepare_mh0_state_policy_views();
            factorized_distributed_start = std::chrono::steady_clock::now();
            begin_factorized_production_evaluation();
            metal_h1_fusion_enabled = false;
            factorized_prepared_evaluation_count += 1;
            factorized_topology_validation_skip_count += 1;
            ensure_execution_result_capacity(
                num_receivers, num_feature_nodes, execution_active_edges);
            Kokkos::deep_copy(
                factorized_execution_space, node_energies, 0.0);
            Kokkos::deep_copy(
                factorized_execution_space, atom_forces, 0.0);
            Kokkos::deep_copy(
                factorized_execution_space, dual_layer_workspace_virial, 0.0);
            Kokkos::deep_copy(
                factorized_execution_space,
                dual_layer_graph_h1_adjoint, Precision(0));
            single_layer_tiled_outputs_ready = false;
            tiled_virial_accumulated = tiled_virial_requested;
            begin_execution_parameter_gradients();
            begin_factorized_observation(num_receivers, execution_active_edges);
            compute_dual_layer_tiled_phase1(num_receivers);
            factorized_execution_space.fence(
                "Dual-layer tiled H1 communication boundary");
            factorized_stage_fence_count += 1;
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            factorized_distributed_num_receivers = num_receivers;
            factorized_distributed_num_feature_nodes = num_feature_nodes;
            factorized_distributed_graph_generation = execution_graph_generation;
            factorized_distributed_xyz = xyz;
            factorized_distributed_r = r;
            factorized_distributed_electric_field = {};
            factorized_distributed_phase =
                FactorizedDistributedPhase::prefix_complete;
            return;
        } catch (...) {
            factorized_distributed_phase = FactorizedDistributedPhase::idle;
            factorized_distributed_num_receivers = 0;
            factorized_distributed_num_feature_nodes = 0;
            factorized_distributed_graph_generation = 0;
            factorized_distributed_xyz = {};
            factorized_distributed_r = {};
            factorized_distributed_electric_field = {};
            throw;
        }
    }

    prepare_mh0_state_policy_views();
    factorized_distributed_start = std::chrono::steady_clock::now();
    begin_factorized_production_evaluation();
    metal_h1_fusion_enabled = false;
    factorized_prepared_evaluation_count += 1;
    factorized_topology_validation_skip_count += 1;

    const auto node_types = Kokkos::View<const int*>(execution_prepared_node_types);
    const auto num_neigh = Kokkos::View<const int*>(execution_prepared_num_neigh);
    const auto neigh_types = Kokkos::View<const int*>(execution_prepared_neigh_types);
    ensure_execution_result_capacity(
        num_receivers, num_feature_nodes, static_cast<int>(r.extent(0)));
    Kokkos::deep_copy(factorized_execution_space, node_energies, 0.0);
    Kokkos::deep_copy(factorized_execution_space, node_forces, 0.0);
    begin_execution_parameter_gradients();

    if (has_zbl) {
        if (use_compact_edge_geometry())
            zbl.compute_ZBL(
                factorized_execution_space,
                num_receivers, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r,
                execution_prepared_unit_direction, node_energies, node_forces);
        else
            zbl.compute_ZBL(
                factorized_execution_space,
                num_receivers, node_types, num_neigh, neigh_types,
                atomic_numbers, streamed_first_neigh, r, xyz,
                node_energies, node_forces);
    }
    begin_factorized_observation(
        num_receivers,
        static_cast<int>(execution_prepared_neigh_indices.extent(0)));
    compute_Y(xyz, r, use_factorized_async_inference());
    compute_A0_streamed(
        num_receivers, node_types, num_neigh, neigh_types, r);
    capture_standard_r0_output(num_receivers);
    compute_A0_scaled(
        num_receivers, node_types, num_neigh, neigh_types, r);
    if (use_m0_module())
        compute_M0_module(num_receivers, node_types);
    else
        compute_M0(num_receivers, node_types);
    const int prefix_capacity = std::max(
        num_receivers, execution_planned_receivers);
    if (factorized_distributed_prefix_h1.extent(0)
            < static_cast<std::size_t>(prefix_capacity)
        || factorized_distributed_prefix_h1.extent(1)
            != static_cast<std::size_t>(num_LM)
        || factorized_distributed_prefix_h1.extent(2)
            != static_cast<std::size_t>(num_channels)) {
        factorized_execution_space.fence(
            "Replace distributed factorized prefix H1 capacity");
        if (H1.data() == factorized_distributed_prefix_h1.data())
            H1 = {};
        factorized_distributed_prefix_h1 = {};
        factorized_distributed_prefix_h1 =
            decltype(factorized_distributed_prefix_h1)(
                Kokkos::view_alloc(
                    "Distributed factorized prefix H1",
                    Kokkos::WithoutInitializing),
                prefix_capacity, num_LM, num_channels);
        factorized_distributed_prefix_h1_allocation_count += 1;
    }
    H1 = factorized_distributed_prefix_h1;
    if (has_field_coupling) {
        compute_H1_product(num_receivers);
        add_H1_first_residual(num_receivers, node_types, false);
    } else {
        compute_H1(num_receivers);
        add_H1_first_residual(num_receivers, node_types, true);
    }

    factorized_execution_space.fence(
        "Distributed factorized H1 communication boundary");
    factorized_stage_fence_count += 1;
    factorized_distributed_num_receivers = num_receivers;
    factorized_distributed_num_feature_nodes = num_feature_nodes;
    factorized_distributed_graph_generation = execution_graph_generation;
    factorized_distributed_xyz = xyz;
    factorized_distributed_r = r;
    factorized_distributed_electric_field = {};
    factorized_distributed_phase =
        FactorizedDistributedPhase::prefix_complete;
}

template <typename Precision>
void MACEKokkos<Precision>::continue_factorized_distributed_evaluation(
    Kokkos::View<Precision***,Kokkos::LayoutRight> communicated_h1,
    Kokkos::View<const double*> electric_field)
{
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (factorized_distributed_phase
        != FactorizedDistributedPhase::prefix_complete)
        throw std::logic_error(
            "Distributed factorized middle phase requires a completed prefix.");
    if (factorized_distributed_graph_generation == 0
        || factorized_distributed_graph_generation
            != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::logic_error(
            "The distributed factorized graph changed after the prefix phase.");
    const int num_receivers = factorized_distributed_num_receivers;
    const int num_feature_nodes = factorized_distributed_num_feature_nodes;
    if (communicated_h1.extent(0) < static_cast<std::size_t>(num_feature_nodes)
        || communicated_h1.extent(1) != static_cast<std::size_t>(num_LM)
        || communicated_h1.extent(2) != static_cast<std::size_t>(num_channels))
        throw std::invalid_argument(
            "Communicated H1 does not match the distributed graph.");
    if (has_field_coupling) {
        if (electric_field.extent(0) != 3
            && electric_field.extent(0)
                != 3*static_cast<std::size_t>(num_feature_nodes))
            throw std::invalid_argument(
                "Distributed MACEField requires a global or per-feature-node field.");
    } else if (electric_field.extent(0) != 0) {
        throw std::invalid_argument(
            "A field was supplied to a standard MACE evaluation.");
    }

    if (dual_layer_tiled_plan_active) {
        try {
            if (communicated_h1.data() != dual_layer_graph_h1.data()) {
                const auto active_communicated_h1 = Kokkos::subview(
                    communicated_h1,
                    Kokkos::make_pair(
                        std::size_t(0),
                        static_cast<std::size_t>(num_feature_nodes)),
                    Kokkos::ALL, Kokkos::ALL);
                Kokkos::deep_copy(
                    factorized_execution_space,
                    dual_layer_graph_h1, active_communicated_h1);
            }
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            compute_dual_layer_tiled_phase2(num_receivers);
            factorized_execution_space.fence(
                "Dual-layer tiled H1 adjoint communication boundary");
            factorized_stage_fence_count += 1;
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            factorized_distributed_phase =
                FactorizedDistributedPhase::middle_complete;
            return;
        } catch (...) {
            factorized_distributed_phase = FactorizedDistributedPhase::idle;
            factorized_distributed_num_receivers = 0;
            factorized_distributed_num_feature_nodes = 0;
            factorized_distributed_graph_generation = 0;
            factorized_distributed_xyz = {};
            factorized_distributed_r = {};
            factorized_distributed_electric_field = {};
            compact_edge_geometry_active = false;
            single_layer_explicit_feature_positions_device = {};
            throw;
        }
    }

    const auto node_types = Kokkos::View<const int*>(execution_prepared_node_types);
    const auto num_neigh = Kokkos::View<const int*>(execution_prepared_num_neigh);
    const auto neigh_indices =
        Kokkos::View<const int*>(execution_prepared_neigh_indices);
    const auto neigh_types = Kokkos::View<const int*>(execution_prepared_neigh_types);
    const auto xyz = factorized_distributed_xyz;
    const auto r = factorized_distributed_r;
    H1 = communicated_h1;
    factorized_distributed_electric_field = electric_field;

    if (has_field_coupling) {
        compute_field_H1(num_feature_nodes, electric_field);
        compute_H1_linear_up(num_feature_nodes);
    }

    const bool execution_direct_r1 = use_factorized_direct_inference();
    if (execution_direct_r1)
        release_factorized_stateful_workspace();
    if (execution_direct_r1) {
        compute_Phi1_streamed_jit(
            num_receivers, node_types, num_neigh,
            neigh_indices, neigh_types, r);
        if (!use_receiver_local_phi1() && !use_channel_tiled_phi1()) {
            prepare_A1_scale_factors(
                num_receivers, node_types, num_neigh, neigh_types, r);
            compute_A1(num_receivers, !use_factorized_async_inference());
        }
    } else {
        compute_factorized(
            num_receivers, node_types, num_neigh,
            neigh_indices, neigh_types, r);
    }
    compute_A1_scaled(
        num_receivers, node_types, num_neigh, neigh_types, r);
    compute_M1(num_receivers, node_types);
    compute_H2(num_receivers, node_types);
    compute_readouts(num_receivers, node_types, false, false);

    reverse_H2(num_receivers, node_types, false);
    reverse_M1(num_receivers, node_types);
    reverse_A1_scaled(
        num_receivers, node_types, num_neigh, neigh_types, xyz, r);
    if (execution_direct_r1) {
        if (!use_receiver_local_phi1() && !use_channel_tiled_phi1())
            reverse_A1(num_receivers, false);
        reverse_factorized_direct(
            num_receivers, node_types, neigh_indices, neigh_types, xyz, r);
    } else {
        reverse_factorized(
            num_receivers, node_types, num_neigh,
            neigh_indices, neigh_types, xyz, r);
    }
    if (execution_parameter_gradients_enabled) {
        const auto parameter_start = std::chrono::steady_clock::now();
        compute_factorized_parameter_gradients(
            num_receivers, node_types, num_neigh,
            neigh_indices, neigh_types, r);
        execution_parameter_gradients_r1_ms =
            std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-parameter_start).count();
    }
    if (has_field_coupling) {
        reverse_H1_linear_up(num_feature_nodes);
        reverse_field_H1(num_feature_nodes, electric_field);
    }

    factorized_execution_space.fence(
        "Distributed factorized H1 adjoint communication boundary");
    factorized_stage_fence_count += 1;
    factorized_distributed_phase =
        FactorizedDistributedPhase::middle_complete;
}

template <typename Precision>
void MACEKokkos<Precision>::finish_factorized_distributed_evaluation()
{
    if (direct_foundation_pipeline_enabled)
        throw std::invalid_argument(
            "direct_foundation_pipeline does not support distributed evaluation.");
    if (factorized_distributed_phase
        != FactorizedDistributedPhase::middle_complete)
        throw std::logic_error(
            "Distributed factorized suffix requires a completed middle phase.");
    if (factorized_distributed_graph_generation == 0
        || factorized_distributed_graph_generation
            != factorized_prepared_graph_generation
        || factorized_schedule_dirty)
        throw std::logic_error(
            "The distributed factorized graph changed before the suffix phase.");
    const int num_receivers = factorized_distributed_num_receivers;
    const auto node_types = Kokkos::View<const int*>(execution_prepared_node_types);
    const auto num_neigh = Kokkos::View<const int*>(execution_prepared_num_neigh);
    const auto neigh_types = Kokkos::View<const int*>(execution_prepared_neigh_types);
    const auto xyz = factorized_distributed_xyz;
    const auto r = factorized_distributed_r;

    if (dual_layer_tiled_plan_active) {
        try {
            H1 = dual_layer_graph_h1;
            H1_adj = dual_layer_graph_h1_adjoint;
            compute_dual_layer_tiled_phase3(num_receivers);
            factorized_execution_space.fence(
                "Dual-layer tiled energy and force evaluation");
            factorized_evaluation_fence_count += 1;
            factorized_last_evaluation_ms =
                std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()
                    -factorized_distributed_start).count();
            complete_factorized_prepared_evaluation(
                factorized_distributed_graph_generation);
            factorized_distributed_phase = FactorizedDistributedPhase::idle;
            factorized_distributed_num_receivers = 0;
            factorized_distributed_num_feature_nodes = 0;
            factorized_distributed_graph_generation = 0;
            factorized_distributed_xyz = {};
            factorized_distributed_r = {};
            factorized_distributed_electric_field = {};
            const bool prepared_positions_active =
                single_layer_explicit_feature_positions_device.extent(0) != 0;
            compact_edge_geometry_active = false;
            if (prepared_positions_active) {
                single_layer_explicit_feature_positions_device = {};
                validate_prepared_factorized_positions_geometry();
            }
            return;
        } catch (...) {
            factorized_distributed_phase = FactorizedDistributedPhase::idle;
            factorized_distributed_num_receivers = 0;
            factorized_distributed_num_feature_nodes = 0;
            factorized_distributed_graph_generation = 0;
            factorized_distributed_xyz = {};
            factorized_distributed_r = {};
            factorized_distributed_electric_field = {};
            compact_edge_geometry_active = false;
            single_layer_explicit_feature_positions_device = {};
            throw;
        }
    }

    if (has_field_coupling)
        reverse_H1_product(num_receivers);
    else
        reverse_H1(num_receivers);
    if (use_m0_module())
        reverse_M0_module(num_receivers, node_types);
    else
        reverse_M0(num_receivers, node_types);
    reverse_A0_scaled(
        num_receivers, node_types, num_neigh, neigh_types, xyz, r);
    begin_standard_r0_reverse_observation(
        num_receivers,
        static_cast<int>(execution_prepared_neigh_indices.extent(0)));
    reverse_A0_streamed(
        num_receivers, node_types, num_neigh, neigh_types, xyz, r);
    finish_standard_r0_reverse_observation();

    if (execution_parameter_gradients_enabled) {
        const auto parameter_start = std::chrono::steady_clock::now();
        compute_standard_r0_parameter_gradients(
            num_receivers, node_types, num_neigh, neigh_types, r);
        execution_parameter_gradients_r0_ms =
            std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-parameter_start).count();
        const auto density_start = std::chrono::steady_clock::now();
        if (A0_scaled)
            compute_execution_density_parameter_gradients(
                "A0", num_receivers, node_types, num_neigh, neigh_types, r,
                A0, A0_adj);
        if (A1_scaled)
            compute_execution_density_parameter_gradients(
                "A1", num_receivers, node_types, num_neigh, neigh_types, r,
                A1, A1_adj);
        execution_parameter_gradients_density_ms =
            std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-density_start).count();
        execution_parameter_gradients_ready = true;
    }

    factorized_execution_space.fence(
        "Distributed factorized energy and force evaluation");
    factorized_evaluation_fence_count += 1;
    factorized_last_evaluation_ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-factorized_distributed_start).count();
    complete_factorized_prepared_evaluation(
        factorized_distributed_graph_generation);
    factorized_distributed_phase = FactorizedDistributedPhase::idle;
    factorized_distributed_num_receivers = 0;
    factorized_distributed_num_feature_nodes = 0;
    factorized_distributed_graph_generation = 0;
    factorized_distributed_xyz = {};
    factorized_distributed_r = {};
    factorized_distributed_electric_field = {};
}


template class MACEKokkos<float>;
template class MACEKokkos<double>;
