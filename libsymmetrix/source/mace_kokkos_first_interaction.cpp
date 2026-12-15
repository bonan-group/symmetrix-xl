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
#include "sphericart_device.hpp"
#include "spherical_harmonic_device.hpp"

#include "tools_kokkos.hpp"
#include "mace_kokkos.hpp"
#include "mace_kokkos_kernel_launch_detail.hpp"
#ifdef SYMMETRIX_ENABLE_METAL
#include "metal_m0_module.hpp"
#include "metal_r0_module.hpp"
#include "metal_view_registry.hpp"
#endif
#include "device_backend.hpp"
#include "mace_kokkos_jit_plugin_detail.hpp"
#include "mace_jit_r0_arguments.hpp"
#include "mace_standard_m0.hpp"
#include "mace_standard_r0.hpp"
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
#include "mace_kokkos_spherical_harmonics_detail.hpp"

namespace {

int resolve_r0_coordinate_reverse_blocks(
    const std::size_t edge_count,
    const int persistent_blocks,
    const int threads_per_block,
    const int compute_units)
{
#if defined(KOKKOS_ENABLE_CUDA)
    // Coordinate reverse is an edge-grid-stride kernel. Once the selected
    // grid makes each thread revisit many edge records, add one launch step
    // while retaining the profile's small-work behavior and ceiling.
    constexpr std::size_t minimum_grid_stride_waves = 8;
    constexpr int maximum_blocks_per_compute_unit = 8;
    if (edge_count == 0 || persistent_blocks <= 0 || threads_per_block <= 0
        || compute_units <= 0)
        return persistent_blocks;
    const auto initial_workers = static_cast<std::size_t>(persistent_blocks)
        *static_cast<std::size_t>(threads_per_block);
    if (edge_count < initial_workers * minimum_grid_stride_waves)
        return persistent_blocks;
    const auto maximum_blocks = static_cast<std::size_t>(compute_units)
        *static_cast<std::size_t>(maximum_blocks_per_compute_unit);
    const auto candidate = std::min(
        static_cast<std::size_t>(persistent_blocks) * 2, maximum_blocks);
    return candidate > static_cast<std::size_t>(persistent_blocks)
        && candidate <= static_cast<std::size_t>(std::numeric_limits<int>::max())
        ? static_cast<int>(candidate) : persistent_blocks;
#else
    static_cast<void>(edge_count);
    static_cast<void>(threads_per_block);
    static_cast<void>(compute_units);
    return persistent_blocks;
#endif
}

template <typename Precision>
SymmetrixJitR0PreparedArgsV2 lower_r0_prepared_arguments(
    const symmetrix::execution::R0LogicalArguments<Precision>& logical,
    const bool reverse)
{
    const auto radial = SymmetrixJitR0SplineV1{
        sizeof(SymmetrixJitR0SplineV1), logical.radial.edge_types,
        logical.radial.intervals, logical.radial.functions, logical.radial.h,
        logical.radial.x0, logical.radial.coefficients};
    const auto density = SymmetrixJitR0SplineV1{
        sizeof(SymmetrixJitR0SplineV1), logical.density.edge_types,
        logical.density.intervals, logical.density.functions, logical.density.h,
        logical.density.x0, logical.density.coefficients};
    return {
        .struct_size = sizeof(SymmetrixJitR0PreparedArgsV2),
        .receiver_base = logical.receiver_base,
        .num_nodes = logical.num_nodes,
        .num_edges = logical.num_edges,
        .active_type_count = logical.active_type_count,
        .channels = logical.channels,
        .l_max = logical.l_max,
        .coordinates_are_unit = logical.coordinates_are_unit ? 1 : 0,
        .apply_density_scale = logical.apply_density_scale ? 1 : 0,
        .use_precomputed_scale_adjoint =
            logical.use_precomputed_scale_adjoint ? 1 : 0,
        .node_types = logical.node_types,
        .num_neigh = logical.num_neigh,
        .first_neigh = logical.first_neigh,
        .neigh_types = logical.neigh_types,
        .edge_receivers = logical.edge_receivers,
        .type_to_active = logical.type_to_active,
        .coordinates = reverse ? logical.coordinates : nullptr,
        .radius = logical.radius,
        .radial = radial,
        .density = density,
        .harmonics = logical.harmonics,
        .harmonic_gradients = reverse ? logical.harmonic_gradients : nullptr,
        .output = logical.output,
        .output_adjoint = reverse ? logical.output_adjoint : nullptr,
        .density_state = logical.density_state,
        .precomputed_scale_adjoint = logical.precomputed_scale_adjoint,
        .directed_forces = reverse ? logical.directed_forces : nullptr,
        .cutoff = logical.cutoff,
        .edge_weights = logical.edge_weights};
}

} // namespace

template <typename Precision>
void MACEKokkos<Precision>::compute_Y(
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const bool evaluator_stream,
    const int edge_begin,
    const int edge_count)
{
    const bool compact_geometry = use_compact_edge_geometry();
    const std::size_t available_edges = compact_geometry || r.extent(0) != 0
        ? r.extent(0) : xyz.extent(0)/3;
    const std::size_t num_edges = edge_count < 0
        ? available_edges : static_cast<std::size_t>(edge_count);
    if (edge_begin < 0 || edge_count < -1
        || static_cast<std::size_t>(edge_begin)+num_edges > available_edges)
        throw std::invalid_argument(
            "Spherical-harmonic edge interval exceeds the geometry extent.");
    if ((!compact_geometry
            && (xyz.extent(0)%3 != 0 || xyz.extent(0) < 3*num_edges))
        || (compact_geometry
            && execution_prepared_unit_direction.extent(0) < 3*num_edges))
        throw std::invalid_argument(
            "Spherical-harmonic coordinates do not cover all edge radii.");
    const int num = static_cast<int>(num_edges);
    const int harmonics = num_lm;
    const std::size_t harmonic_values =
        static_cast<std::size_t>(num)*harmonics;
    if (Y.size() < harmonic_values)
        Kokkos::realloc(Kokkos::WithoutInitializing, Y, harmonic_values);
    if (use_y_only_direct_harmonics()) {
        if (harmonics != 16 || l_max != 3)
            throw std::logic_error(
                "Direct retained-Y execution requires l_max=3.");
        Y_grad = decltype(Y_grad)();
        Y_grad_shuffled = decltype(Y_grad_shuffled)();
        xyz_shuffled = decltype(xyz_shuffled)();
        const auto execution_space = evaluator_stream
            ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
        const auto active_r = Kokkos::subview(
            r, Kokkos::make_pair(
                static_cast<std::size_t>(edge_begin),
                static_cast<std::size_t>(edge_begin)+num_edges));
#ifdef SYMMETRIX_ENABLE_METAL
        if constexpr (std::is_same_v<Precision, float>) {
            // Every Y consumer runs on the GPU; Y is written in place.
            if (metal_r0_module && compact_geometry && edge_begin == 0) {
                execution_space.fence();
                metal_views->map(execution_prepared_unit_direction);
                metal_views->map(Y);
                metal_r0_module->harmonic_values(
                    num_edges, harmonics, r_cut,
                    execution_prepared_unit_direction.data(), r.data(), Y.data());
                if (num > 0)
                    execution_direct_harmonic_launch_count += 1;
                return;
            }
        }
#endif
        if (compact_geometry) {
            const auto active_direction = Kokkos::subview(
                execution_prepared_unit_direction,
                Kokkos::make_pair(
                    static_cast<std::size_t>(3)*edge_begin,
                    static_cast<std::size_t>(3)*(edge_begin+num_edges)));
            symmetrix::launch_spherical_harmonic_values_from_directions<3>(
                execution_space, active_direction, active_r, r_cut,
                Y, num);
        } else {
            const auto active_xyz = Kokkos::subview(
                xyz, Kokkos::make_pair(
                    static_cast<std::size_t>(3)*edge_begin,
                    static_cast<std::size_t>(3)*(edge_begin+num_edges)));
            symmetrix::launch_spherical_harmonic_values_from_directions<3>(
                execution_space, active_xyz, active_r, r_cut, Y, num);
        }
        if (num > 0)
            execution_direct_harmonic_launch_count += 1;
        if (!evaluator_stream)
            execution_space.fence("Complete direct spherical harmonic values");
        return;
    }
    if (edge_begin != 0 || edge_count >= 0)
        throw std::logic_error(
            "Tiled spherical harmonics require direct Y-only execution.");
    ensure_mh0_y_gradient_capacity(harmonic_values);
    if (use_mh0_adjoint_reuse())
        Y_grad_shuffled = Y_grad;
    else if ((Y_grad_shuffled.data() != nullptr
            && Y_grad_shuffled.data() == Y_grad.data())
        || Y_grad_shuffled.size() < Y_grad.size()) {
        const auto execution_space = evaluator_stream
            ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
        execution_space.fence("Replace raw spherical harmonic gradients");
        Y_grad_shuffled = decltype(Y_grad_shuffled)();
        Y_grad_shuffled = decltype(Y_grad_shuffled)(
            Kokkos::view_alloc(
                "Execution raw spherical harmonic gradients",
                Kokkos::WithoutInitializing),
            Y_grad.size());
    }
    if (xyz_shuffled.size() < 3*static_cast<std::size_t>(num))
        Kokkos::realloc(
            Kokkos::WithoutInitializing, xyz_shuffled,
            3*static_cast<std::size_t>(num));
    ensure_spherical_harmonics_state();

    auto Y = this->Y;
    auto Y_grad = this->Y_grad;
    auto Y_grad_shuffled = this->Y_grad_shuffled;
    auto xyz_shuffled = this->xyz_shuffled;
    const auto unit_direction = execution_prepared_unit_direction;
    const double normalization_factor = 2*std::sqrt(M_PI);

#if defined(KOKKOS_ENABLE_HIP) && !defined(SYMMETRIX_SPHERICART_HIP)
    const auto execution_space = evaluator_stream
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    Kokkos::parallel_for(
        "shuffle_xyz",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num),
        KOKKOS_LAMBDA (const int i) {
            const std::size_t edge = static_cast<std::size_t>(i);
            xyz_shuffled(3*edge) = compact_geometry
                ? unit_direction(3*edge+2) : xyz(3*edge+2);
            xyz_shuffled(3*edge+1) = compact_geometry
                ? unit_direction(3*edge) : xyz(3*edge);
            xyz_shuffled(3*edge+2) = compact_geometry
                ? unit_direction(3*edge+1) : xyz(3*edge+1);
        });
    symmetrix::launch_spherical_harmonics_device(
        execution_space, xyz_shuffled, Y, Y_grad_shuffled, num, l_max);
    if (num > 0) {
        execution_sphericart_launch_count += 1;
        execution_sphericart_async_launch_count += 1;
    }
    using large_range_policy = Kokkos::RangePolicy<
        Kokkos::DefaultExecutionSpace,Kokkos::IndexType<std::size_t>>;
    Kokkos::parallel_for(
        "normalize_Y", large_range_policy(
            execution_space, 0, harmonic_values),
        KOKKOS_LAMBDA (const std::size_t i) { Y(i) *= normalization_factor; });
    Kokkos::parallel_for(
        "unshuffle_normalize_Y_grad",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num),
        KOKKOS_LAMBDA (const int i) {
            const std::size_t edge = static_cast<std::size_t>(i);
            const Precision gradient_scale = static_cast<Precision>(
                normalization_factor)
                *(compact_geometry
                    ? Precision(1)/static_cast<Precision>(r(edge))
                    : Precision(1));
            for (int lm=0; lm<harmonics; ++lm) {
                const auto x = Y_grad_shuffled(3*edge*harmonics+lm);
                const auto y = Y_grad_shuffled(
                    3*edge*harmonics+harmonics+lm);
                const auto z = Y_grad_shuffled(
                    3*edge*harmonics+2*harmonics+lm);
                Y_grad(3*edge*harmonics+lm) = gradient_scale*y;
                Y_grad(3*edge*harmonics+harmonics+lm) = gradient_scale*z;
                Y_grad(3*edge*harmonics+2*harmonics+lm) = gradient_scale*x;
            }
        });
#elif !defined(SYMMETRIX_SPHERICART_CUDA) && !defined(SYMMETRIX_SPHERICART_HIP)
    static_cast<void>(evaluator_stream);
    Kokkos::parallel_for("shuffle_xyz", num, KOKKOS_LAMBDA (const int i) {
        const std::size_t edge = static_cast<std::size_t>(i);
        xyz_shuffled(3*edge) = compact_geometry
            ? unit_direction(3*edge+2) : xyz(3*edge+2);
        xyz_shuffled(3*edge+1) = compact_geometry
            ? unit_direction(3*edge) : xyz(3*edge);
        xyz_shuffled(3*edge+2) = compact_geometry
            ? unit_direction(3*edge+1) : xyz(3*edge+1);
    });
    Kokkos::fence();

    const auto active_xyz = Kokkos::subview(
        xyz_shuffled,
        Kokkos::make_pair(std::size_t(0), 3*static_cast<std::size_t>(num)));
    const auto active_Y = Kokkos::subview(
        Y, Kokkos::make_pair(std::size_t(0), harmonic_values));
    const auto active_raw_gradient = Kokkos::subview(
        Y_grad_shuffled,
        Kokkos::make_pair(std::size_t(0), 3*harmonic_values));
    auto h_xyz = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), active_xyz);
    auto h_Y = Kokkos::create_mirror_view(active_Y);
    auto h_raw_gradient = Kokkos::create_mirror_view(active_raw_gradient);
    spherical_harmonics_state->calculator.compute_array_with_gradients(
        h_xyz.data(), 3*static_cast<std::size_t>(num),
        h_Y.data(), harmonic_values,
        h_raw_gradient.data(), 3*harmonic_values);
    if (num > 0)
        execution_sphericart_launch_count += 1;
    Kokkos::deep_copy(active_Y, h_Y);
    Kokkos::deep_copy(active_raw_gradient, h_raw_gradient);

    using large_range_policy = Kokkos::RangePolicy<
        Kokkos::DefaultExecutionSpace,Kokkos::IndexType<std::size_t>>;
    Kokkos::parallel_for("normalize_Y", large_range_policy(0, harmonic_values),
        KOKKOS_LAMBDA (const std::size_t i) {
            Y(i) *= normalization_factor;
        });
    Kokkos::parallel_for("unshuffle_normalize_Y_grad", num,
        KOKKOS_LAMBDA (const int i) {
            const std::size_t edge = static_cast<std::size_t>(i);
            const Precision gradient_scale = static_cast<Precision>(
                normalization_factor)
                *(compact_geometry
                    ? Precision(1)/static_cast<Precision>(r(edge))
                    : Precision(1));
            for (int lm=0; lm<harmonics; ++lm) {
                const auto x = Y_grad_shuffled(3*edge*harmonics+lm);
                const auto y = Y_grad_shuffled(
                    3*edge*harmonics+harmonics+lm);
                const auto z = Y_grad_shuffled(
                    3*edge*harmonics+2*harmonics+lm);
                Y_grad(3*edge*harmonics+lm) = gradient_scale*y;
                Y_grad(3*edge*harmonics+harmonics+lm) = gradient_scale*z;
                Y_grad(3*edge*harmonics+2*harmonics+lm) = gradient_scale*x;
            }
        });
    Kokkos::fence();

#else
    const auto execution_space = evaluator_stream
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    Kokkos::parallel_for(
        "shuffle_xyz",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num),
        KOKKOS_LAMBDA (const int i) {
            const std::size_t edge = static_cast<std::size_t>(i);
            xyz_shuffled(3*edge) = compact_geometry
                ? unit_direction(3*edge+2) : xyz(3*edge+2);
            xyz_shuffled(3*edge+1) = compact_geometry
                ? unit_direction(3*edge) : xyz(3*edge);
            xyz_shuffled(3*edge+2) = compact_geometry
                ? unit_direction(3*edge+1) : xyz(3*edge+1);
        });

    if (evaluator_stream) {
        spherical_harmonics_state->calculator.compute_with_gradients_async(
            xyz_shuffled.data(), num, Y.data(), Y_grad_shuffled.data(),
            symmetrix::native_device_stream(execution_space));
        if (num > 0)
            execution_sphericart_async_launch_count += 1;
    } else {
        execution_space.fence("Prepare device spherical-harmonic coordinates");
        spherical_harmonics_state->calculator.compute_with_gradients(
            xyz_shuffled.data(), num, Y.data(), Y_grad_shuffled.data());
    }
    if (num > 0)
        execution_sphericart_launch_count += 1;

    Kokkos::parallel_for(
        "normalize_Y",
        Kokkos::RangePolicy<
            Kokkos::DefaultExecutionSpace,Kokkos::IndexType<std::size_t>>(
            execution_space, 0, harmonic_values),
        KOKKOS_LAMBDA (const std::size_t i) {
            Y(i) *= normalization_factor;
        });
    Kokkos::parallel_for(
        "unshuffle_normalize_Y_grad",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num),
        KOKKOS_LAMBDA (const int i) {
            const std::size_t edge = static_cast<std::size_t>(i);
            const Precision gradient_scale = static_cast<Precision>(
                normalization_factor)
                *(compact_geometry
                    ? Precision(1)/static_cast<Precision>(r(edge))
                    : Precision(1));
            for (int lm=0; lm<harmonics; ++lm) {
                const auto x = Y_grad_shuffled(3*edge*harmonics+lm);
                const auto y = Y_grad_shuffled(
                    3*edge*harmonics+harmonics+lm);
                const auto z = Y_grad_shuffled(
                    3*edge*harmonics+2*harmonics+lm);
                Y_grad(3*edge*harmonics+lm) = gradient_scale*y;
                Y_grad(3*edge*harmonics+harmonics+lm) = gradient_scale*z;
                Y_grad(3*edge*harmonics+2*harmonics+lm) = gradient_scale*x;
            }
        });
    if (!evaluator_stream)
        execution_space.fence("Complete CUDA spherical harmonics");
#endif
}


template <typename Precision>
void MACEKokkos<Precision>::compute_A0_streamed(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r,
    const int workspace_edge_begin)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    const double* edge_weights = alchemical_edge_weights.extent(0) == 0
        ? nullptr : alchemical_edge_weights.data();
    if (num_active_types == 0)
        throw std::runtime_error("MACEKokkos radial cache has not been prepared.");
    ensure_mh0_a0_forward_capacity(num_nodes);
    standard_r0_module_active = use_r0_comparison_dispatch();
    if (standard_r0_module_active) {
        if (A0_scaled && standard_r0_density_state.extent(0)
                < static_cast<std::size_t>(num_nodes))
            Kokkos::realloc(standard_r0_density_state, num_nodes);
        symmetrix::execution::R0LogicalArguments<Precision> r0_arguments{
            .num_nodes = num_nodes,
            .num_edges = static_cast<std::int64_t>(r.extent(0)),
            .workspace_edge_begin = workspace_edge_begin,
            .active_type_count = num_active_types,
            .type_to_active_count = static_cast<std::int64_t>(type_to_active.extent(0)),
            .channels = num_channels,
            .l_max = l_max,
            .harmonic_count = num_lm,
            .apply_density_scale = A0_scaled,
            .node_types = node_types.data(),
            .num_neigh = num_neigh.data(),
            .first_neigh = streamed_first_neigh.data(),
            .neigh_types = neigh_types.data(),
            .type_to_active = type_to_active.data(),
            .radius = r.data(),
            .radial = {
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(0)),
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(1)),
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(3)),
                R0_spline_h, R0_spline_min, R0_spline_coefficients.data()},
            .harmonics = Y.data(),
            .output = A0.data(),
            .density_state = standard_r0_density_state.data(),
            .cutoff = r_cut,
            .edge_weights = edge_weights,
        };
        if (A0_scaled)
            r0_arguments.density = {
                static_cast<std::uint32_t>(A0_splines.edge_type_count()),
                static_cast<std::uint32_t>(A0_splines.interval_count()),
                static_cast<std::uint32_t>(A0_splines.function_count()),
                A0_splines.spline_h(), A0_splines.spline_x0(),
                A0_splines.coefficient_data()};
        if (selected_r0_implementation == R0Implementation::device_module
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if (!r0_device_module_ready())
                throw std::runtime_error(
                    "Execution R0 device-module forward is unavailable.");
            const auto forward_work_items = static_cast<std::size_t>(num_nodes)
                *static_cast<std::size_t>(num_lm)
                *static_cast<std::size_t>(num_channels);
            const int persistent_blocks = resolve_execution_persistent_blocks(
                symmetrix::standard_r0::module_id,
                execution_space,
                forward_work_items,
                "r0_forward");
            if (persistent_blocks <= 0)
                throw std::runtime_error(
                    "Execution R0 device-module forward has no launch profile.");
            const auto args =
                symmetrix::execution::lower_r0_device_arguments(r0_arguments);
            ExecutionDeviceBackend::DeviceGuard device_guard(
                ExecutionDeviceBackend::device_ordinal(execution_space));
            void* stream = reinterpret_cast<void*>(
                ExecutionDeviceBackend::native_stream(execution_space));
            if (A0_scaled) {
                r0_device_module->launch_r0_density_prepare(
                    args, stream, persistent_blocks);
                standard_r0_module_launch_count += 1;
                r0_device_module_launch_count += 1;
            }
            if ((r0_device_module->capabilities()
                    &SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2)!=0
                && execution_prepared_neighbor_offsets.data()!=nullptr
                && (r0_arguments.num_edges==0
                    || (execution_prepared_neighbor_edges.data()!=nullptr
                        && execution_prepared_r0_edge_types.data()!=nullptr))) {
                auto prepared_args =
                    lower_r0_prepared_arguments(r0_arguments, false);
                prepared_args.receiver_type_offsets =
                    execution_prepared_neighbor_offsets.data();
                prepared_args.ordered_edges =
                    execution_prepared_neighbor_edges.data();
                prepared_args.ordered_pair_ids =
                    execution_prepared_r0_edge_types.data();
                r0_device_module->launch_r0_prepared_forward(
                    prepared_args, stream, persistent_blocks);
                standard_r0_prepared_forward_launch_count += 1;
            } else {
                r0_device_module->launch_r0_forward(
                    args, stream, persistent_blocks);
            }
            standard_r0_module_launch_count += 1;
            r0_device_module_launch_count += 1;
            standard_r0_density_scale_fused = A0_scaled;
            return;
#else
            throw std::runtime_error(
                "Execution R0 device modules require a device backend.");
#endif
        }
        if constexpr (symmetrix::execution::host_execution_space<
                Kokkos::DefaultExecutionSpace>)
        if (selected_r0_implementation == R0Implementation::host_plugin
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active && workspace_edge_begin == 0) {
            if (!r0_host_plugin_ready())
                throw std::runtime_error(
                    "Execution R0 host-plugin forward is unavailable.");
            const auto args =
                symmetrix::execution::lower_r0_host_arguments(r0_arguments);
            const auto& descriptor = r0_host_plugin->descriptor();
            if (A0_scaled) {
                const auto range = descriptor.density_prepare_range;
                const std::int64_t batches =
                    (static_cast<std::int64_t>(num_nodes)
                        +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2-1)
                    /SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
                Kokkos::parallel_for(
                    "MACEKokkos::r0_host_density_prepare",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                        Kokkos::IndexType<std::int64_t>>(
                        execution_space, 0, batches),
                    [=] (const std::int64_t batch) {
                        const std::int64_t begin =
                            batch*SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
                        const std::int64_t end = begin
                                +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                            < args.num_nodes
                            ? begin+SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                            : args.num_nodes;
                        range(&args, begin, end);
                    });
                standard_r0_module_launch_count += 1;
            }
            const std::int64_t channel_tiles =
                (static_cast<std::int64_t>(num_channels)
                    +SYMMETRIX_JIT_R0_HOST_FORWARD_CHANNEL_TILE_V1-1)
                /SYMMETRIX_JIT_R0_HOST_FORWARD_CHANNEL_TILE_V1;
            const std::int64_t work_items =
                static_cast<std::int64_t>(num_nodes)*channel_tiles;
            const auto range = descriptor.forward_range;
            const std::int64_t batches =
                (work_items+SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2-1)
                /SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
            Kokkos::parallel_for(
                "MACEKokkos::r0_host_forward",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::int64_t>>(
                    execution_space, 0, batches),
                [=] (const std::int64_t batch) {
                    const std::int64_t begin =
                        batch*SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
                    const std::int64_t end = begin
                            +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2 < work_items
                        ? begin+SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                        : work_items;
                    range(&args, begin, end);
                });
            standard_r0_module_launch_count += 1;
            standard_r0_density_scale_fused = A0_scaled;
            return;
        }
        if (A0_scaled) {
            const auto launch_density = [&]<bool ApplyEdgeWeights>() {
                symmetrix::standard_r0::launch_density_prepare<ApplyEdgeWeights>(
                    execution_space, r0_arguments);
            };
            if (edge_weights == nullptr)
                launch_density.template operator()<false>();
            else
                launch_density.template operator()<true>();
            standard_r0_module_launch_count += 1;
        }
#ifdef SYMMETRIX_ENABLE_METAL
        if constexpr (std::is_same_v<Precision, float>) {
            if (metal_r0_module && workspace_edge_begin == 0
                    && Y.extent(0) >= r.extent(0)*A0.extent(1)) {
                execution_space.fence();
                metal_views->map(Y);
                metal_views->map(A0);
                metal_r0_module->forward(
                symmetrix::execution::metal::MetalR0Graph{
                    num_nodes, num_active_types, r_cut,
                    node_types.data(), node_types.extent(0),
                    num_neigh.data(), streamed_first_neigh.data(),
                    neigh_types.data(), type_to_active.data(),
                    type_to_active.extent(0), r.data(), r.extent(0)},
                symmetrix::execution::metal::MetalR0Spline{
                    R0_spline_h, R0_spline_min,
                    R0_spline_coefficients.data(),
                    R0_spline_coefficients.extent(0),
                    R0_spline_coefficients.extent(1),
                    R0_spline_coefficients.extent(3)},
                    static_cast<std::int32_t>(A0.extent(2)),
                    static_cast<std::int32_t>(A0.extent(1)),
                    Y.data(),
                    A0_scaled ? standard_r0_density_state.data() : nullptr,
                    A0.data());
                standard_r0_module_launch_count += 1;
                standard_r0_density_scale_fused = A0_scaled;
                return;
            }
        }
#endif
        bool use_fused_r0_forward = false;
#ifdef KOKKOS_ENABLE_HIP
        if constexpr (std::is_same_v<Precision,float>)
            use_fused_r0_forward = single_layer_readout;
#endif
        const auto launch_standard_forward = [&]<bool ApplyEdgeWeights>() {
            if (use_fused_r0_forward)
                symmetrix::standard_r0::launch_forward_all_l<ApplyEdgeWeights>(
                    execution_space, r0_arguments);
            else
                symmetrix::standard_r0::launch_forward<ApplyEdgeWeights>(
                    execution_space, r0_arguments);
        };
        if (edge_weights == nullptr)
            launch_standard_forward.template operator()<false>();
        else
            launch_standard_forward.template operator()<true>();
        standard_r0_module_launch_count += 1;
        standard_r0_density_scale_fused = A0_scaled;
        return;
    }
    standard_r0_density_scale_fused = false;
    if (use_factorized_async_inference())
        Kokkos::deep_copy(execution_space, A0, Precision(0));
    else
        Kokkos::deep_copy(A0, Precision(0));
    const int l_max = this->l_max;
    const int num_lm = this->num_lm;
    const int num_channels = this->num_channels;
    const int num_types = num_active_types;
    const double h = R0_spline_h;
    const double x0 = R0_spline_min;
    const auto coefficients = R0_spline_coefficients;
    const int num_intervals = coefficients.extent(1);
    const auto type_to_active = this->type_to_active;
    const auto first_neigh = streamed_first_neigh;
    const auto Y = this->Y;
    auto A0 = this->A0;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    using spline_coordinate_type = Precision;
    const Kokkos::TeamPolicy<> policy(
        execution_space, num_nodes*(l_max+1), 1, 32);
#else
    using spline_coordinate_type = double;
    const Kokkos::TeamPolicy<> policy(
        execution_space, num_nodes*(l_max+1), Kokkos::AUTO, 32);
#endif
    const bool apply_edge_weights = edge_weights != nullptr;
    Kokkos::parallel_for(
        "MACEKokkos::compute_A0_streamed",
        policy,
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int work = team_member.league_rank();
            const std::size_t node = static_cast<std::size_t>(
                work/(l_max+1));
            const int l = work%(l_max+1);
            const int lm_begin = l*l;
            const int lm_end = (l+1)*(l+1);
            const int type_i = type_to_active(node_types(node));
            const int i0 = first_neigh(node);
            for (int j=0; j<num_neigh(node); ++j) {
                const int ij = i0+j;
                const std::size_t edge = static_cast<std::size_t>(ij);
                const Precision weight = apply_edge_weights
                    ? static_cast<Precision>(edge_weights[edge]) : Precision(1);
                const int type_j = type_to_active(neigh_types(ij));
                const int edge_type = type_i*num_types+type_j;
                int interval = static_cast<int>(Kokkos::floor((r(ij)-x0)/h));
                spline_coordinate_type x = static_cast<spline_coordinate_type>(
                    r(ij)-x0-h*interval);
                if (interval < 0) {
                    interval = 0;
                    x = 0.0;
                } else if (interval >= num_intervals) {
                    interval = num_intervals-1;
                    x = h;
                }
                const spline_coordinate_type xx = x*x;
                const spline_coordinate_type xxx = xx*x;
                Kokkos::parallel_for(
                    Kokkos::TeamVectorRange(team_member, num_channels),
                    [=] (const int k) {
                        const int function = l*num_channels+k;
                        const Precision value =
                            coefficients(edge_type,interval,0,function)
                            + coefficients(edge_type,interval,1,function)*x
                            + coefficients(edge_type,interval,2,function)*xx
                            + coefficients(edge_type,interval,3,function)*xxx;
                        const std::size_t workspace_edge =
                            edge-static_cast<std::size_t>(workspace_edge_begin);
                        for (int lm=lm_begin; lm<lm_end; ++lm)
                            A0(node,lm,k) += weight*value*Y(
                                workspace_edge*num_lm+lm);
                    });
            }
        });
    complete_device_stage("MACEKokkos::compute_A0_streamed");
}

template <typename Precision>
bool MACEKokkos<Precision>::metal_r0_reverse_admitted(
    const int receiver_base,
    const int edge_begin) const
{
#ifdef SYMMETRIX_ENABLE_METAL
    return metal_r0_module && receiver_base == 0 && edge_begin == 0
        && !single_layer_tiled_plan_active && !dual_layer_tiled_plan_active;
#else
    (void)receiver_base;
    (void)edge_begin;
    return false;
#endif
}

template <typename Precision>
template <class ExecutionSpace, class CoordinateView>
void MACEKokkos<Precision>::metal_r0_coordinate_reverse(
    const ExecutionSpace& execution_space,
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    const CoordinateView& coordinates,
    const bool coordinates_are_unit,
    Kokkos::View<const double*> r)
{
#ifdef SYMMETRIX_ENABLE_METAL
    if constexpr (std::is_same_v<Precision, float>) {
        const std::size_t edges = r.extent(0);
        execution_space.fence();
        metal_views->map(A0_adj);
        using CoordinateScalar = typename CoordinateView::non_const_value_type;
        metal_r0_module->coordinate_reverse(
            symmetrix::execution::metal::MetalR0Graph{
                num_nodes, num_active_types, r_cut,
                node_types.data(), node_types.extent(0),
                num_neigh.data(), streamed_first_neigh.data(),
                neigh_types.data(), type_to_active.data(),
                type_to_active.extent(0), r.data(), edges},
            symmetrix::execution::metal::MetalR0Spline{
                R0_spline_h, R0_spline_min,
                R0_spline_coefficients.data(),
                R0_spline_coefficients.extent(0),
                R0_spline_coefficients.extent(1),
                R0_spline_coefficients.extent(3)},
            static_cast<std::int32_t>(A0_adj.extent(2)),
            static_cast<std::int32_t>(A0_adj.extent(1)),
            coordinates.data(),
            static_cast<std::uint32_t>(sizeof(CoordinateScalar)),
            coordinates_are_unit,
            A0_adj.data(),
            node_forces.data());
        if (A0_scaled) {
            // Density-scale term of the standard owner, kept in FP64 on the
            // host: one spline evaluation per active edge.
            const auto density_scale = A0_splines;
            const auto density_state = standard_r0_density_state;
            const auto first_neigh = streamed_first_neigh;
            const auto type_map = type_to_active;
            const auto forces = node_forces;
            const int active_type_count = num_active_types;
            const double cutoff = r_cut;
            Kokkos::parallel_for(
                "MetalR0::density_scale_forces",
                Kokkos::RangePolicy<ExecutionSpace>(execution_space, 0, num_nodes),
                KOKKOS_LAMBDA (const int receiver) {
                    const int receiver_type = type_map(node_types(receiver));
                    const int edge_begin = first_neigh(receiver);
                    const double density_factor = density_state(receiver);
                    for (int local_edge=0; local_edge<num_neigh(receiver);
                         ++local_edge) {
                        const int edge = edge_begin+local_edge;
                        if (!(r(edge) < cutoff))
                            continue;
                        const int neighbor_type = type_map(neigh_types(edge));
                        const int density_edge_type =
                            receiver_type <= neighbor_type
                            ? receiver_type*(2*active_type_count-receiver_type-1)/2
                                +neighbor_type
                            : neighbor_type*(2*active_type_count-neighbor_type-1)/2
                                +receiver_type;
                        double density_value = 0.0;
                        double density_derivative = 0.0;
                        density_scale.evaluate_function(
                            density_edge_type, r(edge), 0,
                            density_value, density_derivative);
                        const double contribution =
                            density_factor*density_derivative;
                        for (int k=0; k<3; ++k)
                            forces(3*edge+k) += contribution
                                *symmetrix::standard_r0::direction_component<Precision>(
                                    coordinates, r, edge, k, coordinates_are_unit);
                    }
                });
        }
    }
#else
    (void)execution_space;
    (void)num_nodes;
    (void)node_types;
    (void)num_neigh;
    (void)neigh_types;
    (void)coordinates;
    (void)coordinates_are_unit;
    (void)r;
#endif
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_A0_streamed(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r,
    const int receiver_base,
    const int edge_begin,
    const int edge_count)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    const double* edge_weights = alchemical_edge_weights.extent(0) == 0
        ? nullptr : alchemical_edge_weights.data();
    const int active_edge_count = edge_count < 0
        ? static_cast<int>(r.extent(0)) : edge_count;
    if (receiver_base < 0 || edge_begin < 0 || active_edge_count < 0
        || static_cast<std::size_t>(edge_begin)+active_edge_count > r.extent(0))
        throw std::invalid_argument(
            "R0 reverse requires a valid receiver base and edge interval.");
    if (standard_r0_module_active) {
        Kokkos::View<int*> edge_receivers;
        if (dual_layer_tiled_plan_active) {
            edge_receivers = Kokkos::subview(
                dual_layer_edge_local_receivers,
                Kokkos::make_pair(
                    std::size_t(0),
                    static_cast<std::size_t>(active_edge_count)));
        } else {
            edge_receivers = execution_edge_receivers;
        }
        const bool compact = use_compact_edge_geometry();
        symmetrix::execution::R0LogicalArguments<Precision> r0_arguments{
            .receiver_base = static_cast<std::uint32_t>(receiver_base),
            .num_nodes = num_nodes,
            .num_edges = active_edge_count,
            .edge_begin = edge_begin,
            .workspace_edge_begin = edge_begin,
            .active_type_count = num_active_types,
            .type_to_active_count = static_cast<std::int64_t>(type_to_active.extent(0)),
            .channels = num_channels,
            .l_max = l_max,
            .harmonic_count = num_lm,
            .coordinates_are_unit = compact,
            .apply_density_scale = A0_scaled,
            .node_types = node_types.data(),
            .num_neigh = num_neigh.data(),
            .first_neigh = streamed_first_neigh.data(),
            .neigh_types = neigh_types.data(),
            .edge_receivers = edge_receivers.data(),
            .type_to_active = type_to_active.data(),
            .coordinates = compact
                ? static_cast<const void*>(
                    execution_prepared_unit_direction.data())
                : static_cast<const void*>(xyz.data()),
            .radius = r.data(),
            .radial = {
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(0)),
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(1)),
                static_cast<std::uint32_t>(R0_spline_coefficients.extent(3)),
                R0_spline_h, R0_spline_min, R0_spline_coefficients.data()},
            .harmonics = Y.data(),
            .harmonic_gradients = Y_grad.data(),
            .output = A0.data(),
            .output_adjoint = A0_adj.data(),
            .density_state = standard_r0_density_state.data(),
            .directed_forces = node_forces.data(),
            .cutoff = r_cut,
            .edge_weights = edge_weights,
        };
        if (A0_scaled)
            r0_arguments.density = {
                static_cast<std::uint32_t>(A0_splines.edge_type_count()),
                static_cast<std::uint32_t>(A0_splines.interval_count()),
                static_cast<std::uint32_t>(A0_splines.function_count()),
                A0_splines.spline_h(), A0_splines.spline_x0(),
                A0_splines.coefficient_data()};
        if (selected_r0_implementation == R0Implementation::device_module
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if (!r0_device_module_ready())
                throw std::runtime_error(
                    "Execution R0 device-module reverse is unavailable.");
            const auto environment = execution_device_execution_environment();
            const int base_persistent_blocks = std::max(
                1, r0_device_persistent_blocks_per_compute_unit
                    *environment.compute_unit_count);
            // The profile's grid-stride rule is the static fallback.
            const int static_persistent_blocks =
                resolve_r0_coordinate_reverse_blocks(
                    static_cast<std::size_t>(active_edge_count),
                    base_persistent_blocks,
                    r0_device_module->threads_per_block(),
                    environment.compute_unit_count);
            const auto args =
                symmetrix::execution::lower_r0_device_arguments(r0_arguments);
            const bool prepared_launch =
                (r0_device_module->capabilities()
                    & SYMMETRIX_JIT_OPERATOR_R0_PREPARED_CSR_V2)!=0
                && execution_prepared_neighbor_offsets.data()!=nullptr
                && (r0_arguments.num_edges==0
                    || (execution_prepared_neighbor_edges.data()!=nullptr
                        && execution_prepared_r0_edge_types.data()!=nullptr));
            const int persistent_blocks = resolve_r0_device_module_blocks(
                prepared_launch
                    ? symmetrix::execution::R0LaunchStage::
                        prepared_coordinate_reverse
                    : symmetrix::execution::R0LaunchStage::coordinate_reverse,
                static_cast<std::int64_t>(args.num_edges),
                args.harmonic_gradients != nullptr,
                static_persistent_blocks, execution_space,
                "r0_coordinate_reverse");
            ExecutionDeviceBackend::DeviceGuard device_guard(
                ExecutionDeviceBackend::device_ordinal(execution_space));
            void* stream = reinterpret_cast<void*>(
                ExecutionDeviceBackend::native_stream(execution_space));
            if (prepared_launch) {
                auto prepared_args =
                    lower_r0_prepared_arguments(r0_arguments, true);
                prepared_args.receiver_type_offsets =
                    execution_prepared_neighbor_offsets.data();
                prepared_args.ordered_edges =
                    execution_prepared_neighbor_edges.data();
                prepared_args.ordered_pair_ids =
                    execution_prepared_r0_edge_types.data();
                r0_device_module->launch_r0_prepared_coordinate_reverse(
                    prepared_args, stream, persistent_blocks);
                standard_r0_prepared_coordinate_reverse_launch_count += 1;
            } else {
                r0_device_module->launch_r0_coordinate_reverse(
                    args, stream, persistent_blocks);
            }
            standard_r0_module_launch_count += 1;
            r0_device_module_launch_count += 1;
            return;
#else
            throw std::runtime_error(
                "Execution R0 device modules require a device backend.");
#endif
        }
        if constexpr (symmetrix::execution::host_execution_space<
                Kokkos::DefaultExecutionSpace>)
        if (selected_r0_implementation == R0Implementation::host_plugin
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active) {
            if (!r0_host_plugin_ready())
                throw std::runtime_error(
                    "Execution R0 host-plugin reverse is unavailable.");
            const auto args =
                symmetrix::execution::lower_r0_host_arguments(r0_arguments);
            const auto& descriptor = r0_host_plugin->descriptor();
            const auto range = descriptor.coordinate_reverse_range;
            const std::int64_t batches =
                (static_cast<std::int64_t>(num_nodes)
                    +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2-1)
                /SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
            Kokkos::parallel_for(
                "MACEKokkos::r0_host_coordinate_reverse",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::int64_t>>(
                    execution_space, 0, batches),
                [=] (const std::int64_t batch) {
                    const std::int64_t begin =
                        batch*SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
                    const std::int64_t end = begin
                            +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                        < args.num_nodes
                        ? begin+SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                        : args.num_nodes;
                    range(&args, begin, end);
                });
            standard_r0_module_launch_count += 1;
            return;
        }
        const auto launch_standard_reverse = [&]<bool ApplyEdgeWeights> (
                const auto& coordinates, const bool coordinates_are_unit) {
            auto resolved_executor = standard_r0_executor;
            if (resolved_executor == StandardR0Executor::automatic) {
                // Every dual-layer tile has its tile-local edge receivers.
                if (dual_layer_tiled_plan_active)
                    resolved_executor = StandardR0Executor::v2_edge16;
                else if (edge_count >= 0)
                    resolved_executor = StandardR0Executor::v2_receiver;
                else if constexpr (std::is_same_v<
                        typename Kokkos::DefaultExecutionSpace::memory_space,
                        Kokkos::HostSpace>)
                    resolved_executor = StandardR0Executor::v2_receiver;
                else
                    resolved_executor = StandardR0Executor::v2_edge16;
            }
            switch (resolved_executor) {
            case StandardR0Executor::v2_edge16:
            case StandardR0Executor::v2_edge32: {
                const int base_persistent_blocks =
                    resolve_execution_persistent_blocks(
                        symmetrix::standard_r0::module_id,
                        execution_space, r0_arguments.num_edges, "r0_reverse");
                if (base_persistent_blocks <= 0)
                    throw std::runtime_error(
                        "Execution R0 standard-module reverse has no launch profile.");
                const auto environment = execution_device_execution_environment();
                const int persistent_blocks =
                    resolve_r0_coordinate_reverse_blocks(
                        r0_arguments.num_edges, base_persistent_blocks,
                        symmetrix::standard_r0::edge_threads_per_block,
                        environment.compute_unit_count);
                if (standard_r0_executor != StandardR0Executor::v2_edge32)
                    symmetrix::standard_r0::
                        launch_coordinate_reverse_edge16<ApplyEdgeWeights>(
                        execution_space, persistent_blocks, r0_arguments);
                else
                    symmetrix::standard_r0::
                        launch_coordinate_reverse_edge32<ApplyEdgeWeights>(
                        execution_space, persistent_blocks, r0_arguments);
                break;
            }
            default:
#ifdef SYMMETRIX_ENABLE_METAL
                if constexpr (std::is_same_v<Precision, float>) {
                    if (metal_r0_reverse_admitted(receiver_base, edge_begin)) {
                        metal_r0_coordinate_reverse(
                            execution_space, num_nodes, node_types,
                            num_neigh, neigh_types, coordinates,
                            coordinates_are_unit, r);
                        break;
                    }
                }
#endif
                symmetrix::standard_r0::
                    launch_coordinate_reverse<ApplyEdgeWeights>(
                    execution_space, r0_arguments);
                break;
            }
        };
        const auto launch_reverse = [&]<bool ApplyEdgeWeights>() {
            if (use_compact_edge_geometry())
                launch_standard_reverse.template operator()<ApplyEdgeWeights>(
                    execution_prepared_unit_direction, true);
            else
                launch_standard_reverse.template operator()<ApplyEdgeWeights>(
                    xyz, false);
        };
        if (edge_weights == nullptr)
            launch_reverse.template operator()<false>();
        else
            launch_reverse.template operator()<true>();
        standard_r0_module_launch_count += 1;
        return;
    }
    const int l_max = this->l_max;
    const int num_lm = this->num_lm;
    const int num_channels = this->num_channels;
    const int num_types = num_active_types;
    const double h = R0_spline_h;
    const double x0 = R0_spline_min;
    const auto coefficients = R0_spline_coefficients;
    const int num_intervals = coefficients.extent(1);
    const auto type_to_active = this->type_to_active;
    const auto first_neigh = streamed_first_neigh;
    const auto A0_adj = this->A0_adj;
    const auto Y = this->Y;
    const auto Y_grad = this->Y_grad;
    auto node_forces = this->node_forces;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    using force_accumulation_type = Precision;
    const int team_size = std::max(1, std::min(l_max+1, 8));
    const Kokkos::TeamPolicy<> policy(
        execution_space, num_nodes, team_size, 32);
#else
    using force_accumulation_type = double;
    const Kokkos::TeamPolicy<> policy(
        execution_space, num_nodes, Kokkos::AUTO, 32);
#endif
    const bool apply_edge_weights = edge_weights != nullptr;
    Kokkos::parallel_for(
        "MACEKokkos::reverse_A0_streamed",
        policy,
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const std::size_t node = static_cast<std::size_t>(
                team_member.league_rank());
            const int type_i = type_to_active(node_types(node));
            const int i0 = first_neigh(node);
            for (int j=0; j<num_neigh(node); ++j) {
                const int ij = i0+j;
                const std::size_t edge = static_cast<std::size_t>(ij);
                const Precision weight = apply_edge_weights
                    ? static_cast<Precision>(edge_weights[edge]) : Precision(1);
                const std::size_t workspace_edge = edge
                    -static_cast<std::size_t>(edge_begin);
                const int type_j = type_to_active(neigh_types(ij));
                const int edge_type = type_i*num_types+type_j;
                int interval = static_cast<int>(Kokkos::floor((r(ij)-x0)/h));
                force_accumulation_type x =
                    static_cast<force_accumulation_type>(
                        r(ij)-x0-h*interval);
                if (interval < 0) {
                    interval = 0;
                    x = 0.0;
                } else if (interval >= num_intervals) {
                    interval = num_intervals-1;
                    x = h;
                }
                const force_accumulation_type xx = x*x;
                const force_accumulation_type xxx = xx*x;
                const force_accumulation_type x_over_r =
                    static_cast<force_accumulation_type>(
                        xyz(3*edge)/r(ij));
                const force_accumulation_type y_over_r =
                    static_cast<force_accumulation_type>(
                        xyz(3*edge+1)/r(ij));
                const force_accumulation_type z_over_r =
                    static_cast<force_accumulation_type>(
                        xyz(3*edge+2)/r(ij));
                force_accumulation_type f_x, f_y, f_z;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team_member, l_max+1),
                    [=] (const int l,
                         force_accumulation_type& f_x,
                         force_accumulation_type& f_y,
                         force_accumulation_type& f_z) {
                        const int lm_begin = l*l;
                        const int lm_end = (l+1)*(l+1);
                        force_accumulation_type l_fx, l_fy, l_fz;
                        Kokkos::parallel_reduce(
                            Kokkos::ThreadVectorRange(team_member, num_channels),
                            [=] (const int k,
                                 force_accumulation_type& l_fx,
                                 force_accumulation_type& l_fy,
                                 force_accumulation_type& l_fz) {
                                const int function = l*num_channels+k;
                                const Precision c1 = coefficients(edge_type,interval,1,function);
                                const Precision c2 = coefficients(edge_type,interval,2,function);
                                const Precision c3 = coefficients(edge_type,interval,3,function);
                                const Precision value =
                                    coefficients(edge_type,interval,0,function)
                                    + c1*x+c2*xx+c3*xxx;
                                const Precision derivative = c1+2*c2*x+3*c3*xx;
                                for (int lm=lm_begin; lm<lm_end; ++lm) {
                                    const Precision adjoint = weight*A0_adj(node,lm,k);
                                    const Precision radial = derivative
                                        *Y(workspace_edge*num_lm+lm)*adjoint;
                                    const Precision angular = value*adjoint;
                                    l_fx += radial*x_over_r
                                        + angular*Y_grad(
                                            3*workspace_edge*num_lm+lm);
                                    l_fy += radial*y_over_r
                                        + angular*Y_grad(
                                            (3*workspace_edge+1)*num_lm+lm);
                                    l_fz += radial*z_over_r
                                        + angular*Y_grad(
                                            (3*workspace_edge+2)*num_lm+lm);
                                }
                            }, l_fx, l_fy, l_fz);
                        f_x += l_fx;
                        f_y += l_fy;
                        f_z += l_fz;
                    }, f_x, f_y, f_z);
                Kokkos::single(Kokkos::PerTeam(team_member), [=]() {
                    node_forces(3*workspace_edge) -= f_x;
                    node_forces(3*workspace_edge+1) -= f_y;
                    node_forces(3*workspace_edge+2) -= f_z;
                });
            }
        });
    complete_device_stage("MACEKokkos::reverse_A0_streamed");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_A0_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r)
{
    if (not A0_scaled) return;
    if (standard_r0_density_scale_fused) return;
    const bool streamed_recompute =
        uses_prepared_execution(streamed_edges);
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();

    // compute A0 splines
    if (!streamed_recompute && r.size() > A0_spline_values.extent(0)) {
        Kokkos::realloc(A0_spline_values, r.size(), 1);
        Kokkos::realloc(A0_spline_derivs, r.size(), 1);
    }
    if (!streamed_recompute)
        A0_splines.evaluate(
            num_nodes, node_types, num_neigh, neigh_types,
            type_to_active, num_active_types, r,
            A0_spline_values, A0_spline_derivs);

    Kokkos::View<int*> first_neigh;
    if (streamed_recompute)
        first_neigh = streamed_first_neigh;
    else {
        first_neigh = Kokkos::View<int*>("first_neigh", num_nodes);
        Kokkos::parallel_scan("Compute first_neigh",
            num_nodes,
            KOKKOS_LAMBDA (const int i, int& update, const bool final) {
                if (final)
                    first_neigh(i) = update;
                update += num_neigh(i);
            });
    }

    // perform the scaling
    const auto A0_spline_values = this->A0_spline_values;
    const auto A0_spline_derivs = this->A0_spline_derivs;
    const auto A0_splines = this->A0_splines;
    const auto type_to_active = this->type_to_active;
    const auto active_type_count = num_active_types;
    const auto num_channels = this->num_channels;
    const auto num_lm = this->num_lm;
    auto A0 = this->A0;
    Kokkos::parallel_for(
        "MACEKokkos::compute_A0_scaled",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes, Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const std::size_t node = static_cast<std::size_t>(
                team_member.league_rank());
            // compute scale factor
            double A0_scale_factor;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_neigh(node)),
                [=] (const int j, double& lsum) {
                    const int edge = first_neigh(node)+j;
                    if (streamed_recompute) {
                        const int type_i = type_to_active(node_types(node));
                        const int type_j = type_to_active(neigh_types(edge));
                        const int edge_type = type_i <= type_j
                            ? type_i*(2*active_type_count-type_i-1)/2+type_j
                            : type_j*(2*active_type_count-type_j-1)/2+type_i;
                        lsum += A0_splines.evaluate_function(
                            edge_type, r(edge), 0);
                    } else
                        lsum += A0_spline_values(edge,0);
                }, A0_scale_factor);
            A0_scale_factor += 1.0;
            team_member.team_barrier();
            // perform the scaling
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team_member, num_lm*num_channels),
                [=] (int lmk) {
                    A0(node,lmk/num_channels,lmk%num_channels) /= A0_scale_factor;
                });
        });
    if (!streamed_recompute)
        Kokkos::fence();
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_A0_scaled(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> xyz,
    Kokkos::View<const double*> r)
{
    if (not A0_scaled) return;
    if (standard_r0_module_active) {
        const bool precomputed = m0_reverse_captures_a0_scale_adjoint();
        const symmetrix::execution::R0LogicalArguments<Precision> r0_arguments{
            .num_nodes = num_nodes,
            .active_type_count = num_active_types,
            .type_to_active_count = static_cast<std::int64_t>(type_to_active.extent(0)),
            .channels = num_channels,
            .l_max = l_max,
            .harmonic_count = num_lm,
            .apply_density_scale = true,
            .use_precomputed_scale_adjoint = precomputed,
            .node_types = node_types.data(),
            .num_neigh = num_neigh.data(),
            .first_neigh = streamed_first_neigh.data(),
            .neigh_types = neigh_types.data(),
            .type_to_active = type_to_active.data(),
            .radius = r.data(),
            .output = A0.data(),
            .output_adjoint = A0_adj.data(),
            .density_state = standard_r0_density_state.data(),
            .precomputed_scale_adjoint = mh0_a0_scale_adjoint.data(),
            .cutoff = r_cut,
            .edge_weights = alchemical_edge_weights.extent(0) == 0
                ? nullptr : alchemical_edge_weights.data(),
        };
        // Tiled plans run the built-in forward and coordinate reverse, so the
        // density state comes from the built-in prepare: keep the same path.
        if (selected_r0_implementation == R0Implementation::device_module
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            const auto environment = execution_device_execution_environment();
            const int static_persistent_blocks = std::max(
                1, r0_device_persistent_blocks_per_compute_unit
                    *environment.compute_unit_count);
            const auto args =
                symmetrix::execution::lower_r0_device_arguments(r0_arguments);
            const int persistent_blocks = resolve_r0_device_module_blocks(
                symmetrix::execution::R0LaunchStage::reverse_prepare,
                static_cast<std::int64_t>(args.num_nodes),
                args.harmonic_gradients != nullptr,
                static_persistent_blocks, factorized_execution_space,
                "r0_reverse_prepare");
            ExecutionDeviceBackend::DeviceGuard device_guard(
                ExecutionDeviceBackend::device_ordinal(
                    factorized_execution_space));
            r0_device_module->launch_r0_reverse_prepare(
                args,
                reinterpret_cast<void*>(ExecutionDeviceBackend::native_stream(
                    factorized_execution_space)),
                persistent_blocks);
            standard_r0_module_launch_count += 1;
            r0_device_module_launch_count += 1;
            return;
#else
            throw std::runtime_error(
                "Execution R0 device modules require a device backend.");
#endif
        }
        if constexpr (symmetrix::execution::host_execution_space<
                Kokkos::DefaultExecutionSpace>)
        if (selected_r0_implementation == R0Implementation::host_plugin
            && !single_layer_tiled_plan_active
            && !dual_layer_tiled_plan_active) {
            if (!r0_host_plugin_ready())
                throw std::runtime_error(
                    "Execution R0 host-plugin reverse prepare is unavailable.");
            const auto args =
                symmetrix::execution::lower_r0_host_arguments(r0_arguments);
            const auto& descriptor = r0_host_plugin->descriptor();
            const auto range = descriptor.reverse_prepare_range;
            const auto execution_space = factorized_execution_space;
            const std::int64_t batches =
                (static_cast<std::int64_t>(num_nodes)
                    +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2-1)
                /SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
            Kokkos::parallel_for(
                "MACEKokkos::r0_host_reverse_prepare",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::int64_t>>(
                    execution_space, 0, batches),
                [=] (const std::int64_t batch) {
                    const std::int64_t begin =
                        batch*SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2;
                    const std::int64_t end = begin
                            +SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                        < args.num_nodes
                        ? begin+SYMMETRIX_JIT_R0_HOST_OWNER_BATCH_V2
                        : args.num_nodes;
                    range(&args, begin, end);
                });
            standard_r0_module_launch_count += 1;
            return;
        }
        symmetrix::standard_r0::launch_reverse_prepare(
            factorized_execution_space, r0_arguments);
        standard_r0_module_launch_count += 1;
        return;
    }
    if (standard_r0_density_scale_fused) return;
    const bool streamed_recompute =
        uses_prepared_execution(streamed_edges);
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();

    Kokkos::View<int*> first_neigh;
    if (streamed_recompute)
        first_neigh = streamed_first_neigh;
    else {
        first_neigh = Kokkos::View<int*>("first_neigh", num_nodes);
        Kokkos::parallel_scan("Compute first_neigh",
            num_nodes,
            KOKKOS_LAMBDA (const int i, int& update, const bool final) {
                if (final)
                    first_neigh(i) = update;
                update += num_neigh(i);
            });
    }

    // update the derivatives
    // Warning: Assumes node_forces have been initialized elsewhere
    const auto A0 = this->A0;
    const auto A0_adj = this->A0_adj;
    const auto A0_spline_values = this->A0_spline_values;
    const auto A0_spline_derivs = this->A0_spline_derivs;
    const auto A0_splines = this->A0_splines;
    const auto type_to_active = this->type_to_active;
    const auto active_type_count = num_active_types;
    const auto num_channels = this->num_channels;
    const auto num_lm = this->num_lm;
    auto node_forces = this->node_forces;
    Kokkos::parallel_for(
        "MACEKokkos::reverse_A0_scaled",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes, Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const std::size_t node = static_cast<std::size_t>(
                team_member.league_rank());
            // compute scale factor
            double A0_scale_factor;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_neigh(node)),
                [=] (const int j, double& lsum) {
                    const int edge = first_neigh(node)+j;
                    if (streamed_recompute) {
                        const int type_i = type_to_active(node_types(node));
                        const int type_j = type_to_active(neigh_types(edge));
                        const int edge_type = type_i <= type_j
                            ? type_i*(2*active_type_count-type_i-1)/2+type_j
                            : type_j*(2*active_type_count-type_j-1)/2+type_i;
                        lsum += A0_splines.evaluate_function(
                            edge_type, r(edge), 0);
                    } else
                        lsum += A0_spline_values(edge,0);
                }, A0_scale_factor);
            A0_scale_factor += 1.0;
            team_member.team_barrier();
            // update dE/dxyz
            double dA0_dot_A0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_lm*num_channels),
                [=] (const int lmk, double& lsum) {
                    const int lm = lmk / num_channels;
                    const int k = lmk % num_channels;
                    lsum += A0_adj(node,lm,k) * A0(node,lm,k);
                }, dA0_dot_A0);
            team_member.team_barrier();
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team_member, num_neigh(node)),
                [=] (const int j) {
                    const int ij = first_neigh(node) + j;
                    const std::size_t edge = static_cast<std::size_t>(ij);
                    double f;
                    double d;
                    if (streamed_recompute) {
                        const int type_i = type_to_active(node_types(node));
                        const int type_j = type_to_active(neigh_types(ij));
                        const int edge_type = type_i <= type_j
                            ? type_i*(2*active_type_count-type_i-1)/2+type_j
                            : type_j*(2*active_type_count-type_j-1)/2+type_i;
                        A0_splines.evaluate_function(
                            edge_type, r(ij), 0, f, d);
                    } else {
                        f = A0_spline_values(ij,0);
                        d = A0_spline_derivs(ij,0);
                    }
                    node_forces(3*edge+0) += dA0_dot_A0/A0_scale_factor*d*xyz(3*edge+0)/r(ij);
                    node_forces(3*edge+1) += dA0_dot_A0/A0_scale_factor*d*xyz(3*edge+1)/r(ij);
                    node_forces(3*edge+2) += dA0_dot_A0/A0_scale_factor*d*xyz(3*edge+2)/r(ij);
                });
            // update dE/dA0
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team_member, num_lm*num_channels),
                [=] (int lmk) {
                    A0_adj(node,lmk/num_channels,lmk%num_channels) /= A0_scale_factor;
                });
        });
    if (!streamed_recompute)
        Kokkos::fence();
}

template <typename Precision>
void MACEKokkos<Precision>::compute_M0_module(
    const int num_nodes,
    Kokkos::View<const int*> node_types)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    ensure_mh0_m0_forward_capacity(num_nodes);
    const int persistent_blocks =
        selected_m0_implementation == M0Implementation::builtin
        ? resolve_execution_persistent_blocks(
            standard_m0_module_id(), execution_space,
            static_cast<std::size_t>(num_nodes)*num_channels,
            "m0_forward")
        : std::max(
            1, m0_device_persistent_blocks_per_compute_unit
                *execution_device_execution_environment().compute_unit_count);
    if (selected_m0_implementation == M0Implementation::device_module) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (!m0_device_module_ready())
            throw std::runtime_error(
                "Execution M0 device-module forward is unavailable.");
        ExecutionDeviceBackend::DeviceGuard device_guard(
            ExecutionDeviceBackend::device_ordinal(execution_space));
        const SymmetrixJitM0ArgsV1 args{
            sizeof(SymmetrixJitM0ArgsV1), 0u, num_nodes, num_channels, 0,
            node_types.data(), A0.data(), standard_m0_module_weights.data(),
            nullptr, M0.data(), nullptr, nullptr};
        m0_device_module->launch_m0_forward(
            args,
            reinterpret_cast<void*>(
                ExecutionDeviceBackend::native_stream(execution_space)),
            persistent_blocks);
        standard_m0_module_forward_launch_count += 1;
        return;
#else
        throw std::runtime_error(
            "Execution M0 device modules require a device backend.");
#endif
    }
    if (selected_m0_implementation == M0Implementation::host_plugin) {
        if constexpr (symmetrix::execution::host_execution_space<
                Kokkos::DefaultExecutionSpace>) {
            if (!m0_host_plugin_ready())
                throw std::runtime_error(
                    "Execution M0 host-plugin forward is unavailable.");
#ifdef SYMMETRIX_ENABLE_METAL
            if constexpr (std::is_same_v<Precision, float>) {
                if (metal_m0_module) {
                    execution_space.fence();
                    metal_views->map(A0);
                    metal_views->map(M0);
                    // H1 = M0 W_l per degree, fused into this submission;
                    // compute_H1 consumes the result.
                    symmetrix::execution::metal::MetalM0LinearRequest h1_request;
                    const bool fuse_h1 = metal_h1_fusion_enabled
                        && L_max >= 0 && L_max <= 3
                        && M0.extent_int(1) == num_LM
                        && M0.span_is_contiguous()
                        && H1_weights.extent_int(0) == L_max+1
                        && H1_weights.extent_int(1) == num_channels
                        && H1_weights.extent_int(2) == num_channels
                        && H1_weights.span_is_contiguous();
                    if (fuse_h1) {
                        if (H1.extent(0) < M0.extent(0))
                            Kokkos::realloc(H1, M0.extent(0), M0.extent(1), M0.extent(2));
                        metal_views->map(H1);
                        h1_request = {L_max, H1_weights.data(), H1.data()};
                    }
                    metal_m0_module->forward(
                        num_nodes, node_types.data(), A0.data(),
                        standard_m0_module_weights.data(),
                        standard_m0_module_weights.size(), M0.data(),
                        fuse_h1 ? &h1_request : nullptr);
                    standard_m0_module_forward_launch_count += 1;
                    return;
                }
            }
#endif
            const SymmetrixJitM0HostArgsV1 args{
                sizeof(SymmetrixJitM0HostArgsV1), 0u, num_nodes, num_channels, 0,
                node_types.data(), A0.data(), standard_m0_module_weights.data(),
                nullptr, M0.data(), nullptr, nullptr};
            const auto& descriptor = m0_host_plugin->descriptor();
            const int owner_channel_tile = descriptor.capabilities
                &SYMMETRIX_JIT_M0_HOST_CHANNEL_TILED_OWNER_V1
                ? static_cast<int>(descriptor.owner_channel_tile) : 1;
            const std::int64_t owner_channel_tiles =
                (static_cast<std::int64_t>(num_channels)+owner_channel_tile-1)
                /owner_channel_tile;
            const auto owner = descriptor.forward_owner;
            Kokkos::parallel_for(
                "ExecutionM0::host_plugin_forward",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::int64_t>>(
                    execution_space, 0,
                    static_cast<std::int64_t>(num_nodes)*owner_channel_tiles),
                [=] (const std::int64_t index) { owner(&args, index); });
            standard_m0_module_forward_launch_count += 1;
            return;
        } else {
            throw std::runtime_error(
                "Execution M0 host plugins require host execution.");
        }
    }
    const bool launched = persistent_blocks > 0
        && (standard_m0_module_variant
                == StandardM0ModuleVariant::scalar_lmax0
            ? symmetrix::standard_m0::launch_scalar_forward(
                execution_space, persistent_blocks, num_nodes,
                node_types, A0, standard_m0_module_weights, M0)
            : symmetrix::standard_m0::launch_forward(
                execution_space, persistent_blocks, num_nodes,
                node_types, A0, standard_m0_module_weights, M0));
    if (launched) {
        standard_m0_module_forward_launch_count += 1;
        return;
    }
    throw std::runtime_error(
        "Execution M0 standard-module forward failed to launch.");
}

template <typename Precision>
void MACEKokkos<Precision>::launch_M0_module_reverse(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> input,
    Kokkos::View<const Precision***,Kokkos::LayoutRight> output_adjoint,
    Kokkos::View<Precision***,Kokkos::LayoutRight> input_adjoint,
    Kokkos::View<double*> input_scale_adjoint,
    const bool capture_input_scale_adjoint)
{
    const int persistent_blocks =
        selected_m0_implementation == M0Implementation::builtin
        ? resolve_execution_persistent_blocks(
            standard_m0_module_id(), execution_space,
            static_cast<std::size_t>(num_nodes)*num_channels,
            "m0_reverse")
        : std::max(
            1, m0_device_persistent_blocks_per_compute_unit
                *execution_device_execution_environment().compute_unit_count);
    if (selected_m0_implementation == M0Implementation::device_module) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if (!m0_device_module_ready())
            throw std::runtime_error(
                "Execution M0 device-module reverse is unavailable.");
        ExecutionDeviceBackend::DeviceGuard device_guard(
            ExecutionDeviceBackend::device_ordinal(execution_space));
        const SymmetrixJitM0ArgsV1 args{
            sizeof(SymmetrixJitM0ArgsV1), 0u, num_nodes, num_channels,
            capture_input_scale_adjoint ? 1 : 0,
            node_types.data(), input.data(), standard_m0_module_weights.data(),
            output_adjoint.data(), nullptr, input_adjoint.data(),
            input_scale_adjoint.data()};
        m0_device_module->launch_m0_reverse(
            args,
            reinterpret_cast<void*>(
                ExecutionDeviceBackend::native_stream(execution_space)),
            persistent_blocks);
#else
        throw std::runtime_error(
            "Execution M0 device modules require a device backend.");
#endif
    } else if (selected_m0_implementation == M0Implementation::host_plugin) {
        if constexpr (symmetrix::execution::host_execution_space<
                Kokkos::DefaultExecutionSpace>) {
            if (!m0_host_plugin_ready())
                throw std::runtime_error(
                    "Execution M0 host-plugin reverse is unavailable.");
#ifdef SYMMETRIX_ENABLE_METAL
            bool metal_launched = false;
            if constexpr (std::is_same_v<Precision, float>) {
                if (metal_m0_module) {
                    execution_space.fence();
                    metal_views->map(input);
                    metal_views->map(output_adjoint);
                    metal_views->map(input_adjoint);
                    metal_m0_module->reverse(
                        num_nodes, node_types.data(), input.data(),
                        standard_m0_module_weights.data(),
                        standard_m0_module_weights.size(),
                        output_adjoint.data(), input_adjoint.data(),
                        input_scale_adjoint.data(),
                        capture_input_scale_adjoint);
                    metal_launched = true;
                }
            }
            if (!metal_launched) {
#endif
            const SymmetrixJitM0HostArgsV1 args{
                sizeof(SymmetrixJitM0HostArgsV1), 0u, num_nodes, num_channels,
                capture_input_scale_adjoint ? 1 : 0,
                node_types.data(), input.data(), standard_m0_module_weights.data(),
                output_adjoint.data(), nullptr, input_adjoint.data(),
                input_scale_adjoint.data()};
            const auto& descriptor = m0_host_plugin->descriptor();
            const int owner_channel_tile = descriptor.capabilities
                &SYMMETRIX_JIT_M0_HOST_CHANNEL_TILED_OWNER_V1
                ? static_cast<int>(descriptor.owner_channel_tile) : 1;
            const std::int64_t owner_channel_tiles =
                (static_cast<std::int64_t>(num_channels)+owner_channel_tile-1)
                /owner_channel_tile;
            const auto owner = descriptor.reverse_owner;
            Kokkos::parallel_for(
                "ExecutionM0::host_plugin_reverse",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::int64_t>>(
                    execution_space, 0,
                    static_cast<std::int64_t>(num_nodes)*owner_channel_tiles),
                [=] (const std::int64_t index) { owner(&args, index); });
#ifdef SYMMETRIX_ENABLE_METAL
            }
#endif
        } else {
            throw std::runtime_error(
                "Execution M0 host plugins require host execution.");
        }
    } else {
        const bool launched = persistent_blocks > 0
            && (standard_m0_module_variant
                    == StandardM0ModuleVariant::scalar_lmax0
                ? symmetrix::standard_m0::launch_scalar_reverse(
                    execution_space, persistent_blocks, num_nodes,
                    node_types, input, standard_m0_module_weights,
                    output_adjoint, input_adjoint, input_scale_adjoint,
                    capture_input_scale_adjoint)
                : symmetrix::standard_m0::launch_reverse(
                    execution_space, persistent_blocks, num_nodes,
                    node_types, input, standard_m0_module_weights,
                    output_adjoint, input_adjoint, input_scale_adjoint,
                    capture_input_scale_adjoint));
        if (!launched)
            throw std::runtime_error(
                "Execution M0 built-in reverse failed to launch.");
    }
    standard_m0_module_reverse_launch_count += 1;
    if (capture_input_scale_adjoint)
        standard_m0_input_scale_adjoint_launch_count += 1;
}

template <typename Precision>
bool MACEKokkos<Precision>::m0_reverse_captures_a0_scale_adjoint() const
{
    // Under adjoint reuse the built-in M0 reverse writes A0_adj over A0, so it
    // captures the A0 scale adjoint while A0 is still intact. The generated M0
    // keeps A0, and the R0 reverse prepare reduces A0 . A0_adj in a fixed
    // order; its capture would add the channels in arrival order instead.
    const bool generated_m0 =
        selected_m0_implementation == M0Implementation::device_module
        || selected_m0_implementation == M0Implementation::host_plugin;
    return use_mh0_adjoint_reuse() && A0_scaled && !generated_m0;
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_M0_module(
    const int num_nodes,
    Kokkos::View<const int*> node_types)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    const bool reuse_adjoint = use_mh0_adjoint_reuse();
    const bool generated_m0 =
        selected_m0_implementation == M0Implementation::device_module
        || selected_m0_implementation == M0Implementation::host_plugin;
    const bool capture_input_scale_adjoint =
        m0_reverse_captures_a0_scale_adjoint();
    if (reuse_adjoint && !generated_m0)
        A0_adj = A0;
    if (capture_input_scale_adjoint && mh0_a0_scale_adjoint.extent(0)
            < static_cast<std::size_t>(num_nodes))
        Kokkos::realloc(mh0_a0_scale_adjoint, num_nodes);
    if (capture_input_scale_adjoint)
        Kokkos::deep_copy(
            execution_space, mh0_a0_scale_adjoint, double(0));
    if (generated_m0 && A0_adj.data() != nullptr
        && A0_adj.data() == A0.data())
        A0_adj = decltype(A0_adj)();
    if (A0_adj.extent(0) < num_nodes) {
        Kokkos::realloc(A0_adj, A0.extent(0), A0.extent(1), A0.extent(2));
        mh0_a0_adjoint_allocation_count += 1;
    }
    launch_M0_module_reverse(
        execution_space, num_nodes, node_types, A0, M0_adj, A0_adj,
        mh0_a0_scale_adjoint, capture_input_scale_adjoint);
}

template <typename Precision>
void MACEKokkos<Precision>::compute_M0(int num_nodes, Kokkos::View<const int*> node_types)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    ensure_mh0_m0_forward_capacity(num_nodes);
    ensure_m0_polynomial_workspace();
    if (use_factorized_async_inference())
        Kokkos::deep_copy(execution_space, M0, Precision(0));
    else
        Kokkos::deep_copy(M0, Precision(0));
    bool regrown = M0_poly_values_device.extent(0) != M0_poly_values.extent(0);
    for (int LM=0; LM<num_LM; ++LM) {
        if (M0_poly_values(LM).extent(0) < num_nodes) {
            M0_poly_values(LM) = Kokkos::View<Precision***,Kokkos::LayoutRight>(
                Kokkos::view_alloc(std::string("M0_poly_values_")+std::to_string(LM),Kokkos::WithoutInitializing),
                num_nodes, M0_poly_coeff(LM).extent(1), num_channels);
            regrown = true;
        }
    }
    if (regrown)
        fill_device_handles(
            M0_poly_values_device, M0_poly_values,
            "M0_poly_values device handles");

    const auto A0 = this->A0;
    const auto M0_poly_spec = this->M0_poly_spec_device;
    const auto M0_poly_coeff = this->M0_poly_coeff_device;
    const auto M0_poly_values = this->M0_poly_values_device;
    const auto num_channels = this->num_channels;
    const auto num_lm = this->num_lm;
    const auto num_LM = this->num_LM;
    auto M0 = this->M0;

    Kokkos::parallel_for("Compute M0",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*num_LM, Kokkos::AUTO, 32),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int work = team_member.league_rank();
            const std::size_t node = static_cast<std::size_t>(work/num_LM);
            const int LM = work%num_LM;
            // initialize
            Kokkos::parallel_for(
                Kokkos::TeamVectorMDRange<Kokkos::Rank<2,Kokkos::Iterate::Right>,Kokkos::TeamPolicy<>::member_type>(
                    team_member, num_lm, num_channels),
                [&] (const int lm, const int k) {
                    M0_poly_values(LM)(node,lm,k) = A0(node,lm,k);
                    Kokkos::atomic_add(&M0(node,LM,k), M0_poly_coeff(LM)(node_types(node),lm,k) * M0_poly_values(LM)(node,lm,k));
                });
            team_member.team_barrier();
            // forward pass
            for (int p=0; p<M0_poly_spec(LM).extent(0); ++p) {
                const int p0 = M0_poly_spec(LM)(p,0);
                const int p1 = M0_poly_spec(LM)(p,1);
                Kokkos::parallel_for(
                    Kokkos::TeamVectorRange(team_member, num_channels),
                    [&] (const int k) {
                        M0_poly_values(LM)(node,num_lm+p,k) = M0_poly_values(LM)(node,p0,k) * M0_poly_values(LM)(node,p1,k);
                        M0(node,LM,k) += M0_poly_coeff(LM)(node_types(node),num_lm+p,k) * M0_poly_values(LM)(node,num_lm+p,k);
                    });
            }
        });
    complete_device_stage("MACEKokkos::compute_M0");
}
template <typename Precision>
void MACEKokkos<Precision>::reverse_M0(int num_nodes, Kokkos::View<const int*> node_types)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (A0_adj.extent(0) < num_nodes)
        Kokkos::realloc(A0_adj, A0.extent(0), A0.extent(1), A0.extent(2));
    ensure_m0_polynomial_workspace();
    if (use_factorized_async_inference())
        Kokkos::deep_copy(execution_space, A0_adj, Precision(0));
    else
        Kokkos::deep_copy(A0_adj, Precision(0));
    bool regrown = M0_poly_adjoints_device.extent(0) != M0_poly_adjoints.extent(0);
    for (int LM=0; LM<num_LM; ++LM) {
        if (M0_poly_adjoints(LM).extent(0) < num_nodes) {
            M0_poly_adjoints(LM) = Kokkos::View<Precision***,Kokkos::LayoutRight>(
                Kokkos::view_alloc(std::string("M0_poly_adjoints_")+std::to_string(LM),Kokkos::WithoutInitializing),
                num_nodes, M0_poly_coeff(LM).extent(1), num_channels);
            regrown = true;
        }
    }
    if (regrown)
        fill_device_handles(
            M0_poly_adjoints_device, M0_poly_adjoints,
            "M0_poly_adjoints device handles");

    // TODO: prune
    const auto M0_adj = this->M0_adj;
    const auto M0_poly_spec = this->M0_poly_spec_device;
    const auto M0_poly_coeff = this->M0_poly_coeff_device;
    const auto M0_poly_adjoints = this->M0_poly_adjoints_device;
    const auto M0_poly_values = this->M0_poly_values_device;
    const auto num_channels = this->num_channels;
    const auto num_lm = this->num_lm;
    const auto num_LM = this->num_LM;
    auto A0_adj = this->A0_adj;

    Kokkos::parallel_for("Reverse M0",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*num_LM, Kokkos::AUTO, 32),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int work = team_member.league_rank();
            const std::size_t node = static_cast<std::size_t>(work/num_LM);
            const int LM = work%num_LM;
            // initialize
            Kokkos::parallel_for(
                Kokkos::TeamVectorMDRange<
                    Kokkos::Rank<2,Kokkos::Iterate::Right>,Kokkos::TeamPolicy<>::member_type>(
                        team_member, M0_poly_coeff(LM).extent(1), num_channels),
                [&] (const int p, const int k) {
                    M0_poly_adjoints(LM)(node,p,k) = M0_poly_coeff(LM)(node_types(node),p,k);
                });
            team_member.team_barrier();
            // backwards pass
            for (int p=M0_poly_spec(LM).extent(0)-1; p>=0; --p) {
                const int p0 = M0_poly_spec(LM)(p,0);
                const int p1 = M0_poly_spec(LM)(p,1);
                Kokkos::parallel_for(
                    Kokkos::TeamVectorRange(team_member, num_channels),
                    [&] (const int k) {
                        // TODO: use scratch space
                        M0_poly_adjoints(LM)(node,p0,k) += M0_poly_adjoints(LM)(node,num_lm+p,k)*M0_poly_values(LM)(node,p1,k);
                        M0_poly_adjoints(LM)(node,p1,k) += M0_poly_adjoints(LM)(node,num_lm+p,k)*M0_poly_values(LM)(node,p0,k);
                    });
            }
            team_member.team_barrier();
        });
    Kokkos::parallel_for(
        "Reverse M0 deterministic gather",
        Kokkos::MDRangePolicy<Kokkos::Rank<3,Kokkos::Iterate::Right>>(
            execution_space, {0,0,0}, {num_nodes,num_lm,num_channels}),
        KOKKOS_LAMBDA (const int i, const int lm, const int k) {
            const std::size_t node = static_cast<std::size_t>(i);
            Precision adjoint = 0;
            for (int LM=0; LM<num_LM; ++LM)
                adjoint += M0_poly_adjoints(LM)(node,lm,k)*M0_adj(node,LM,k);
            A0_adj(node,lm,k) = adjoint;
        });
    complete_device_stage("MACEKokkos::reverse_M0");
}
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
template <typename Precision>
int MACEKokkos<Precision>::resolve_r0_device_module_blocks(
    const symmetrix::execution::R0LaunchStage stage,
    const std::int64_t base_items,
    const bool retain_harmonic_gradients,
    const int static_blocks,
    const Kokkos::DefaultExecutionSpace& execution_space,
    const std::string_view stage_name)
{
    const auto environment = kernel_launch_environment(execution_space);
    const auto* profile = kernel_launch_profile<Precision>(
        symmetrix::standard_r0::module_id, environment);
    KernelLaunchProfileDiagnostic diagnostic;
    diagnostic.stage = std::string(stage_name);
    // The launch calibrator keys module groups by profile id and applies them
    // through the profile override, which is the setter this path honours. Any
    // other kind is rejected by symmetrix.kernel_launch_calibrate.
    diagnostic.implementation_kind = "module";
    if (r0_device_module)
        diagnostic.implementation_id =
            std::string(r0_device_module->artifact_id());
    int override_blocks = 0;
    if (profile != nullptr) {
        diagnostic.profile_id = std::string(profile->profile_id);
        diagnostic.default_blocks_per_compute_unit =
            profile->persistent_blocks_per_sm;
        diagnostic.calibration_permitted = profile->calibration_permitted;
        for (int index=0; index<profile->calibration_candidate_count; ++index)
            diagnostic.calibration_candidates.push_back(
                profile->calibration_candidates[
                    static_cast<std::size_t>(index)]);
        const auto override = kernel_launch_profile_overrides.find(
            std::string(profile->profile_id));
        if (override != kernel_launch_profile_overrides.end()) {
            if (kernel_launch_policy == KernelLaunchPolicy::automatic) {
                if (!profile->calibration_permitted
                    || !symmetrix::execution::is_calibration_candidate(
                        *profile, override->second))
                    throw std::invalid_argument(
                        "Execution launch override is incompatible with the "
                        "selected profile.");
                override_blocks = override->second;
            } else {
                diagnostic.rejection_reason =
                    "static policy ignores calibration override";
            }
        }
    }
    int blocks = static_blocks;
    if (kernel_launch_policy == KernelLaunchPolicy::static_profile) {
        diagnostic.selection_source = "static";
        diagnostic.active_blocks_per_compute_unit =
            profile == nullptr ? 0 : profile->persistent_blocks_per_sm;
    } else {
        const auto resolution = r0_device_module->resolve_r0_launch_grid(
            stage, base_items, retain_harmonic_gradients, static_blocks,
            environment.multiprocessor_count, override_blocks);
        blocks = resolution.blocks;
        diagnostic.selection_source = resolution.selection_source;
        diagnostic.resident_blocks_per_compute_unit =
            resolution.resident_blocks_per_compute_unit;
        diagnostic.wave_utilization = resolution.wave_utilization;
        diagnostic.active_blocks_per_compute_unit = override_blocks;
        if (resolution.selection_source == "not_persistent") {
            // The launch ignores any persistent cap for this stage, so offering
            // it to the calibrator would tune a knob with no effect.
            diagnostic.calibration_permitted = false;
            diagnostic.active_blocks_per_compute_unit = 0;
        }
        if (!resolution.rejection_reason.empty())
            diagnostic.rejection_reason = resolution.rejection_reason;
    }
    diagnostic.persistent_blocks = blocks;
    kernel_launch_profile_diagnostic_records[diagnostic.stage] = diagnostic;
    return blocks;
}
#endif
template class MACEKokkos<float>;
template class MACEKokkos<double>;
