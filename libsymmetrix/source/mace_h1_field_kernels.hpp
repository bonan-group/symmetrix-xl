#pragma once

#include <cstddef>
#include <cstdint>

#include "Kokkos_Core.hpp"

#include "mace_h1_index.hpp"

namespace symmetrix::mace_h1 {

// Launch geometry of the persistent global-field adjoint kernel. The resolved
// persistent block count is the caller's (the launch profile lives on the
// evaluator); the work-group shape is shared so the caller can size the partial
// sums buffer exactly.
inline constexpr std::size_t field_h1_wave_size = 32;
inline constexpr std::size_t field_h1_threads_per_block = 256;

// Unmanaged rank-3 view over accumulator storage the caller owns. The persistent
// partial sums of the GPU kernel alias an evaluator-owned buffer, so the kernel
// must receive an alias rather than own storage.
template <typename Scalar>
using H1AccumulatorAlias = Kokkos::View<Scalar***, Kokkos::LayoutRight,
    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// The MACEField angular coupling tables: one entry per (input lm, component,
// output lm), with the Wigner-3j symbol and radial path in `entry_coefficient`,
// and the per-component entry lists the per-node adjoint walks.
template <typename Scalar>
struct FieldCouplingTables {
    Kokkos::View<int*> field_entry_input_lm;
    Kokkos::View<int*> field_entry_component;
    Kokkos::View<int*> field_entry_output_lm;
    Kokkos::View<int*> field_entry_path;
    Kokkos::View<int*> field_component_entry_offsets;
    Kokkos::View<int*> field_component_entries;
    Kokkos::View<Scalar*> field_entry_coefficient;
    int num_field_angular_entries = 0;
};

// The learned radial paths the field coupling contracts over.
template <typename Scalar>
struct FieldPathTables {
    Kokkos::View<Scalar***, Kokkos::LayoutRight> field_path_matrix;
    Kokkos::View<Scalar***, Kokkos::LayoutRight> field_path_up_matrix;
    int num_field_paths = 0;
};

// Global-field adjoint of the node-major H1 forward: one reduce over the H1
// buffer whose final() assigns (not accumulates) the field adjoint.
template <typename Scalar, typename InIndex, typename OutIndex>
struct FieldH1ReverseGlobalReducer {
    using value_type = double[];

    static constexpr unsigned value_count = 3;

    int num_channels;
    int num_LM;
    int num_entries;
    InIndex pre_field;
    InIndex adjoint_in;
    OutIndex adjoint_out;
    FieldCouplingTables<Scalar> tables;
    FieldPathTables<Scalar> paths;
    Kokkos::View<const double*> electric_field;
    Kokkos::View<double*> electric_field_adj;

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::size_t index, double local_field_adj[]) const {
        const std::size_t row = static_cast<std::size_t>(num_LM)*num_channels;
        const int i = static_cast<int>(index/row);
        const int input_lm = static_cast<int>(
            (index/static_cast<std::size_t>(num_channels))%num_LM);
        const int input = static_cast<int>(
            index%static_cast<std::size_t>(num_channels));
        Scalar value = adjoint_in(i,input_lm,input);
        const Scalar input_feature = pre_field(i,input_lm,input);
        for (int entry=0; entry<num_entries; ++entry) {
            if (tables.field_entry_input_lm(entry) != input_lm)
                continue;
            const int component = tables.field_entry_component(entry);
            const int output_lm = tables.field_entry_output_lm(entry);
            const int path = tables.field_entry_path(entry);
            const Scalar coefficient = tables.field_entry_coefficient(entry);
            Scalar transformed_adjoint = Scalar(0);
            for (int output=0; output<num_channels; ++output) {
                transformed_adjoint += paths.field_path_matrix(path,input,output)
                    *adjoint_in(i,output_lm,output);
            }
            const Scalar contribution = coefficient*transformed_adjoint;
            value += static_cast<Scalar>(electric_field(component))
                *contribution;
            local_field_adj[component] += static_cast<double>(
                input_feature*contribution);
        }
        adjoint_out(i,input_lm,input) = value;
    }

    KOKKOS_INLINE_FUNCTION
    void init(double update[]) const {
        for (int component=0; component<3; ++component)
            update[component] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(double dst[], const double src[]) const {
        for (int component=0; component<3; ++component)
            dst[component] += src[component];
    }

    KOKKOS_INLINE_FUNCTION
    void final(double update[]) const {
        for (int component=0; component<3; ++component)
            electric_field_adj(component) = update[component];
    }
};

KOKKOS_INLINE_FUNCTION
double deterministic_gpu_wave32_sum(double value) {
#if defined(__CUDA_ARCH__)
    const unsigned mask = __activemask();
    const int lane = (
        threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z))&31;
    for (int offset=16; offset>0; offset/=2) {
        const double other = Kokkos::shfl_down(value, offset, 32, mask);
        const int source_lane = lane+offset;
        if (source_lane < 32 && (mask&(1u<<source_lane)) != 0)
            value += other;
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    for (int offset=16; offset>0; offset/=2)
        value += Kokkos::shfl_down(value, offset, 32);
#endif
    return value;
}

// H1_out = H1_in + sum over the angular entries touching each output lm of the
// field coupling. `in` and `out` must index distinct buffers.
template <typename Scalar, typename InIndex, typename OutIndex>
void field_H1_compose(
    const Kokkos::DefaultExecutionSpace& space,
    const int num_nodes,
    const int L_max,
    const int channels,
    InIndex in,
    OutIndex out,
    Kokkos::View<const double*> electric_field,
    const FieldCouplingTables<Scalar>& tables,
    const FieldPathTables<Scalar>& paths)
{
    const int num_LM = (L_max+1)*(L_max+1);
    const bool global_field = electric_field.size() == 3;
    const int num_entries = tables.num_field_angular_entries;

    Kokkos::parallel_for(
        "MACEKokkos::compute_field_H1",
        Kokkos::MDRangePolicy<
            Kokkos::Rank<3,Kokkos::Iterate::Right>,
            Kokkos::IndexType<std::size_t>>(
            space, {0,0,0}, {num_nodes,num_LM,channels}),
        KOKKOS_LAMBDA (
            const std::size_t i,
            const std::size_t output_lm,
            const std::size_t output) {
        Scalar value = in(
            static_cast<int>(i), static_cast<int>(output_lm),
            static_cast<int>(output));
        const std::size_t field_offset = global_field ? 0 : 3*i;
        for (int entry=0; entry<num_entries; ++entry) {
            if (tables.field_entry_output_lm(entry) != output_lm)
                continue;
            const Scalar angular_field = tables.field_entry_coefficient(entry)
                * static_cast<Scalar>(
                    electric_field(field_offset+tables.field_entry_component(entry)));
            const int path = tables.field_entry_path(entry);
            for (int input=0; input<channels; ++input) {
                value += angular_field
                    * in(static_cast<int>(i),
                         tables.field_entry_input_lm(entry), input)
                    * paths.field_path_matrix(path,input,output);
            }
        }
        out(static_cast<int>(i), static_cast<int>(output_lm),
            static_cast<int>(output)) = value;
    });
}

// Adjoint of field_H1_compose: adjoint_out = adjoint_in + field pushback into
// the input features, and electric_field_adj = d/d(field) of the coupling.
// `pre_field` is the saved pre-field H1 buffer. `global_partial` aliases the
// caller-owned per-warp partial field adjoints of the persistent GPU kernel (it
// must be unmanaged: the caller owns that buffer); `scratch` is the per-node
// field adjoint, which the caller allocates and the launch owns through its
// functor capture.
template <typename Scalar, typename InIndex, typename OutIndex,
          typename AccumulatorScalar = Scalar>
void field_H1_reverse(
    const Kokkos::DefaultExecutionSpace& space,
    const int num_nodes,
    const int L_max,
    const int channels,
    InIndex pre_field,
    InIndex adjoint_in,
    OutIndex adjoint_out,
    Kokkos::View<const double*> electric_field,
    const FieldCouplingTables<Scalar>& tables,
    const FieldPathTables<Scalar>& paths,
    Kokkos::View<double*> electric_field_adj,
    H1AccumulatorAlias<AccumulatorScalar> global_partial,
    Kokkos::View<AccumulatorScalar***, Kokkos::LayoutRight> scratch,
    const int persistent_blocks = 0)
{
    const int num_LM = (L_max+1)*(L_max+1);
    const int num_channels = channels;
    const int num_entries = tables.num_field_angular_entries;
    const bool global_field = electric_field.size() == 3;
    const std::int64_t h1_lm = num_LM;
    const std::int64_t h1_channels = channels;

    if (global_field) {
        const std::size_t input_count =
            static_cast<std::size_t>(num_nodes)*h1_lm*h1_channels;
        #if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (persistent_blocks > 0) {
            constexpr std::size_t wave_size = field_h1_wave_size;
            constexpr std::size_t threads_per_block =
                field_h1_threads_per_block;
            const std::size_t worker_count =
                static_cast<std::size_t>(persistent_blocks)*threads_per_block;
            const std::size_t partial_count = worker_count/wave_size;
            auto field_partial = global_partial;
            Kokkos::parallel_for(
                "MACEKokkos::reverse_field_H1_global_features",
                Kokkos::TeamPolicy<>(
                    space, persistent_blocks, threads_per_block),
                KOKKOS_LAMBDA (
                    const Kokkos::TeamPolicy<>::member_type& team_member) {
                const std::size_t worker =
                    static_cast<std::size_t>(team_member.league_rank())
                        *threads_per_block
                    +static_cast<std::size_t>(team_member.team_rank());
                double field_0 = 0.0;
                double field_1 = 0.0;
                double field_2 = 0.0;
                const std::size_t row =
                    static_cast<std::size_t>(h1_lm)*h1_channels;
                for (std::size_t index=worker; index<input_count;
                     index+=worker_count) {
                    const int i = static_cast<int>(index/row);
                    const int input_lm = static_cast<int>(
                        (index/static_cast<std::size_t>(h1_channels))%h1_lm);
                    const int input = static_cast<int>(
                        index%static_cast<std::size_t>(h1_channels));
                    Scalar value = adjoint_in(i,input_lm,input);
                    const Scalar input_feature =
                        pre_field(i,input_lm,input);
                    for (int entry=0; entry<num_entries; ++entry) {
                        if (tables.field_entry_input_lm(entry) != input_lm)
                            continue;
                        const int component = tables.field_entry_component(entry);
                        const int path = tables.field_entry_path(entry);
                        Scalar transformed_adjoint = Scalar(0);
                        for (int output=0; output<num_channels; ++output) {
                            transformed_adjoint +=
                                paths.field_path_matrix(path,input,output)
                                *adjoint_in(i,
                                    tables.field_entry_output_lm(entry),output);
                        }
                        const Scalar contribution =
                            tables.field_entry_coefficient(entry)
                            *transformed_adjoint;
                        value += static_cast<Scalar>(electric_field(component))
                            *contribution;
                        const double field_contribution = static_cast<double>(
                            input_feature*contribution);
                        if (component == 0)
                            field_0 += field_contribution;
                        else if (component == 1)
                            field_1 += field_contribution;
                        else
                            field_2 += field_contribution;
                    }
                    adjoint_out(i,input_lm,input) = value;
                }
                field_0 = deterministic_gpu_wave32_sum(field_0);
                field_1 = deterministic_gpu_wave32_sum(field_1);
                field_2 = deterministic_gpu_wave32_sum(field_2);
                if ((worker&(wave_size-1)) == 0) {
                    const std::size_t partial = worker/wave_size;
                    field_partial(partial,0,0) = field_0;
                    field_partial(partial,1,0) = field_1;
                    field_partial(partial,2,0) = field_2;
                }
                });
            for (int component=0; component<3; ++component) {
                auto component_adjoint =
                    Kokkos::subview(electric_field_adj, component);
                using ComponentMemorySpace =
                    typename decltype(component_adjoint)::memory_space;
                Kokkos::parallel_reduce(
                    "MACEKokkos::reverse_field_H1_global_reduce",
                    Kokkos::RangePolicy<
                        Kokkos::DefaultExecutionSpace,
                        Kokkos::IndexType<std::size_t>>(
                        space, 0, partial_count),
                    KOKKOS_LAMBDA (
                        const std::size_t partial, double& value) {
                        value += field_partial(partial,component,0);
                    },
                    Kokkos::Sum<double,ComponentMemorySpace>(
                        component_adjoint));
            }
        } else
        #endif
        {
            Kokkos::parallel_reduce(
                "MACEKokkos::reverse_field_H1_global",
                Kokkos::RangePolicy<
                    Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    space, 0, input_count),
                FieldH1ReverseGlobalReducer<Scalar,InIndex,OutIndex>{
                    num_channels, num_LM, num_entries,
                    pre_field, adjoint_in, adjoint_out, tables, paths,
                    electric_field, electric_field_adj});
        }
    } else {
        Kokkos::parallel_for(
            "MACEKokkos::reverse_field_H1_features",
            Kokkos::MDRangePolicy<
                Kokkos::Rank<3,Kokkos::Iterate::Right>,
                Kokkos::IndexType<std::size_t>>(
                space, {0,0,0}, {num_nodes,h1_lm,h1_channels}),
            KOKKOS_LAMBDA (
                const std::size_t i,
                const std::size_t input_lm,
                const std::size_t input) {
                Scalar value = adjoint_in(
                    static_cast<int>(i), static_cast<int>(input_lm),
                    static_cast<int>(input));
                const std::size_t field_offset = 3*i;
                for (int entry=0; entry<num_entries; ++entry) {
                    if (tables.field_entry_input_lm(entry) != input_lm)
                        continue;
                    const Scalar angular_field =
                        tables.field_entry_coefficient(entry)
                        *static_cast<Scalar>(electric_field(
                            field_offset+tables.field_entry_component(entry)));
                    const int path = tables.field_entry_path(entry);
                    for (int output=0; output<num_channels; ++output) {
                        value += angular_field
                            *paths.field_path_matrix(path,input,output)
                            *adjoint_in(static_cast<int>(i),
                                tables.field_entry_output_lm(entry),output);
                    }
                }
                adjoint_out(static_cast<int>(i),
                    static_cast<int>(input_lm), static_cast<int>(input)) = value;
            });

        Kokkos::parallel_for(
            "MACEKokkos::reverse_field_H1_field",
            Kokkos::MDRangePolicy<
                Kokkos::Rank<2,Kokkos::Iterate::Right>,
                Kokkos::IndexType<std::size_t>>(
                space, {0,0}, {num_nodes,3}),
            KOKKOS_LAMBDA (const std::size_t i, const std::size_t component) {
                double value = 0.0;
                for (int entry=0; entry<num_entries; ++entry) {
                    if (tables.field_entry_component(entry) != component)
                        continue;
                    const int path = tables.field_entry_path(entry);
                    for (int input=0; input<num_channels; ++input) {
                        const Scalar input_value =
                            pre_field(static_cast<int>(i),
                                tables.field_entry_input_lm(entry),input);
                        for (int output=0; output<num_channels; ++output) {
                            value += static_cast<double>(
                                tables.field_entry_coefficient(entry)
                                *paths.field_path_matrix(path,input,output)
                                *input_value
                                *adjoint_in(static_cast<int>(i),
                                    tables.field_entry_output_lm(entry),output));
                        }
                    }
                }
                scratch(i,component,0) = value;
            });
        Kokkos::parallel_for(
            "MACEKokkos::reverse_field_H1_field_copy",
            Kokkos::MDRangePolicy<
                Kokkos::Rank<2,Kokkos::Iterate::Right>,
                Kokkos::IndexType<std::size_t>>(
                space, {0,0}, {num_nodes,3}),
            KOKKOS_LAMBDA (const std::size_t i, const std::size_t component) {
                electric_field_adj(3*i+component) = scratch(i,component,0);
            });
    }
    Kokkos::parallel_for(
        "MACEKokkos::reverse_field_H1_copy_out",
        Kokkos::MDRangePolicy<
            Kokkos::Rank<3,Kokkos::Iterate::Right>,
            Kokkos::IndexType<std::size_t>>(
            space, {0,0,0}, {num_nodes,h1_lm,h1_channels}),
        KOKKOS_LAMBDA (
            const std::size_t i,
            const std::size_t lm,
            const std::size_t channel) {
            adjoint_in(static_cast<int>(i), static_cast<int>(lm),
                static_cast<int>(channel))
                = adjoint_out(static_cast<int>(i), static_cast<int>(lm),
                    static_cast<int>(channel));
        });
}

// Angular mix of one compiled path's channel GEMM temp into the target H1
// slab: out[i, l_out*m_out, :] += sum_{m_in} W_p[m_out, m_in] * Z_p[i, m_in, :]
// with W_p[m_out, m_in] = sum_{e: path p} coefficient_e * E[component_e].
// `z` is the per-path GEMM temp [num_nodes*(2*l_in+1), channels] row-major; the
// target slab starts from the identity term the caller copied in beforehand,
// so this kernel only adds the field contribution. Each target element is
// written by exactly one thread.
template <typename Scalar, typename OutIndex>
void field_H1_compose_mix(
    const Kokkos::DefaultExecutionSpace& space,
    const int num_nodes,
    const int path_index,
    const int path_l_in,
    const int path_l_out,
    const int channels,
    Kokkos::View<const Scalar*> z,
    OutIndex out,
    Kokkos::View<const double*> electric_field,
    FieldCouplingTables<Scalar> tables,
    FieldPathTables<Scalar> paths)
{
    static_cast<void>(paths);
    const int num_entries = tables.num_field_angular_entries;
    const int input_components = 2*path_l_in+1;
    const int output_components = 2*path_l_out+1;
    const int input_lm_offset = path_l_in*path_l_in;
    const int output_lm_offset = path_l_out*path_l_out;

    Kokkos::parallel_for(
        "MACEKokkos::compose_field_H1_mix",
        Kokkos::MDRangePolicy<
            Kokkos::Rank<3,Kokkos::Iterate::Right>,
            Kokkos::IndexType<std::size_t>>(
            space, {0,0,0}, {num_nodes,output_components,channels}),
        KOKKOS_LAMBDA (
            const std::size_t i,
            const std::size_t output_m,
            const std::size_t output) {
        Scalar value = Scalar(0);
        for (int entry=0; entry<num_entries; ++entry) {
            if (tables.field_entry_path(entry) != path_index)
                continue;
            const int input_m =
                tables.field_entry_input_lm(entry)-input_lm_offset;
            const int entry_output_m =
                tables.field_entry_output_lm(entry)-output_lm_offset;
            if (entry_output_m != static_cast<int>(output_m))
                continue;
            const Scalar angular_field =
                tables.field_entry_coefficient(entry)
                *static_cast<Scalar>(electric_field(
                    tables.field_entry_component(entry)));
            const std::size_t row = i*static_cast<std::size_t>(
                input_components)+static_cast<std::size_t>(input_m);
            value += angular_field*z(
                row*static_cast<std::size_t>(channels)+output);
        }
        const int node = static_cast<int>(i);
        const int lm = output_lm_offset+static_cast<int>(output_m);
        const int channel = static_cast<int>(output);
        out(node, lm, channel) = out(node, lm, channel) + value;
    });
}

// Adjoint angular mix: adj_Z_p[i, m_in, :] = sum_{m_out} W_p[m_out, m_in] *
// adjoint_in[i, l_out*m_out, :], the per-source-channel adjoint temp the
// reverse channel GEMM then contracts with M_p^T. Same W construction as the
// forward mix; each target element is written by exactly one thread.
template <typename Scalar, typename InIndex>
void field_H1_reverse_mix(
    const Kokkos::DefaultExecutionSpace& space,
    const int num_nodes,
    const int path_index,
    const int path_l_in,
    const int path_l_out,
    const int channels,
    InIndex adjoint_in,
    Kokkos::View<Scalar*> adj_z,
    Kokkos::View<const double*> electric_field,
    FieldCouplingTables<Scalar> tables,
    FieldPathTables<Scalar> paths)
{
    static_cast<void>(paths);
    const int num_entries = tables.num_field_angular_entries;
    const int input_components = 2*path_l_in+1;
    const int output_components = 2*path_l_out+1;
    const int input_lm_offset = path_l_in*path_l_in;
    const int output_lm_offset = path_l_out*path_l_out;

    Kokkos::parallel_for(
        "MACEKokkos::reverse_field_H1_mix",
        Kokkos::MDRangePolicy<
            Kokkos::Rank<3,Kokkos::Iterate::Right>,
            Kokkos::IndexType<std::size_t>>(
            space, {0,0,0}, {num_nodes,input_components,channels}),
        KOKKOS_LAMBDA (
            const std::size_t i,
            const std::size_t input_m,
            const std::size_t input) {
        Scalar value = Scalar(0);
        for (int entry=0; entry<num_entries; ++entry) {
            if (tables.field_entry_path(entry) != path_index)
                continue;
            const int entry_input_m =
                tables.field_entry_input_lm(entry)-input_lm_offset;
            if (entry_input_m != static_cast<int>(input_m))
                continue;
            const Scalar angular_field =
                tables.field_entry_coefficient(entry)
                *static_cast<Scalar>(electric_field(
                    tables.field_entry_component(entry)));
            value += angular_field*adjoint_in(
                static_cast<int>(i),
                tables.field_entry_output_lm(entry),
                static_cast<int>(input));
        }
        const std::size_t row = i*static_cast<std::size_t>(
            input_components)+input_m;
        adj_z(row*static_cast<std::size_t>(channels)+input) = value;
    });
}

// Fixed-range reducer for one path's field-adjoint contribution: for each
// (node, m_in, m_out) it takes the channel dot of the S1 adjoint with the
// forward temp Z_p and scatters the path's Wigner coefficients into the three
// field components. The reducer owns a three-double local view, so Kokkos
// joins deterministic partial sums (no atomics, no order-of-arrival writes)
// and only final() touches the caller's per-path partial slot.
template <typename Scalar, typename InIndex>
struct FieldH1AdjointPathReducer {
    using value_type = double[];

    static constexpr unsigned value_count = 3;

    int num_channels;
    int input_components;
    int output_components;
    int input_lm_offset;
    int output_lm_offset;
    int path_index;
    int num_entries;
    InIndex adjoint_in;
    Kokkos::View<const Scalar*> z;
    Kokkos::View<double*> path_partial;
    FieldCouplingTables<Scalar> tables;

    KOKKOS_INLINE_FUNCTION
    void operator()(const std::size_t index, double local[]) const {
        const std::size_t plane =
            static_cast<std::size_t>(input_components)*output_components;
        const int i = static_cast<int>(index/plane);
        const int remainder = static_cast<int>(index%plane);
        const int input_m = remainder/output_components;
        const int output_m = remainder%output_components;
        const int input_lm = input_lm_offset+input_m;
        const int output_lm = output_lm_offset+output_m;
        const std::size_t row =
            static_cast<std::size_t>(i)*input_components+input_m;
        double dot = 0.0;
        for (int channel=0; channel<num_channels; ++channel)
            dot += static_cast<double>(adjoint_in(i, output_lm, channel))
                *static_cast<double>(z(
                    row*static_cast<std::size_t>(num_channels)+channel));
        for (int entry=0; entry<num_entries; ++entry) {
            if (tables.field_entry_path(entry) != path_index)
                continue;
            if (tables.field_entry_input_lm(entry) != input_lm)
                continue;
            if (tables.field_entry_output_lm(entry) != output_lm)
                continue;
            local[tables.field_entry_component(entry)] +=
                static_cast<double>(tables.field_entry_coefficient(entry))
                *dot;
        }
    }

    KOKKOS_INLINE_FUNCTION
    void init(double update[]) const {
        for (int component=0; component<3; ++component)
            update[component] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(double dst[], const double src[]) const {
        for (int component=0; component<3; ++component)
            dst[component] += src[component];
    }

    KOKKOS_INLINE_FUNCTION
    void final(double update[]) const {
        for (int component=0; component<3; ++component)
            path_partial(component) = update[component];
    }
};

// One deterministic fixed-range reduction per path into the caller's per-path
// partial slot (a [num_paths, 3] view row); the caller sums the slots with a
// second fixed-range reduction, so the field adjoint stays a hardware-stable
// tree reduction across runs.
template <typename Scalar, typename InIndex>
void field_H1_field_adjoint_reduce(
    const Kokkos::DefaultExecutionSpace& space,
    const int num_nodes,
    const int path_index,
    const int path_l_in,
    const int path_l_out,
    const int channels,
    InIndex adjoint_in,
    Kokkos::View<const Scalar*> z,
    Kokkos::View<const double*> electric_field,
    FieldCouplingTables<Scalar> tables,
    FieldPathTables<Scalar> paths,
    Kokkos::View<double*> path_partial)
{
    static_cast<void>(electric_field);
    static_cast<void>(paths);
    const int input_components = 2*path_l_in+1;
    const int output_components = 2*path_l_out+1;
    const int input_lm_offset = path_l_in*path_l_in;
    const int output_lm_offset = path_l_out*path_l_out;
    const std::size_t count = static_cast<std::size_t>(num_nodes)
        *static_cast<std::size_t>(input_components)
        *static_cast<std::size_t>(output_components);
    // No zero-range early return: the caller's partial slots are retained
    // workspace, so the reduce must still run its init()/final() on an empty
    // range and overwrite this path's slot with zeros. Skipping it would let
    // the final partial-sum reducer consume a stale nonzero slot.
    Kokkos::parallel_reduce(
        "MACEKokkos::field_H1_adjoint_reduce",
        Kokkos::RangePolicy<
            Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            space, 0, count),
        FieldH1AdjointPathReducer<Scalar,InIndex>{
            channels, input_components, output_components,
            input_lm_offset, output_lm_offset, path_index,
            tables.num_field_angular_entries, adjoint_in, z,
            path_partial, tables});
}

}  // namespace symmetrix::mace_h1
