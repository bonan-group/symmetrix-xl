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
#include "sphericart_cuda.hpp"
#include "spherical_harmonic_device.hpp"

#include "tools_kokkos.hpp"
#include "mace_kokkos.hpp"
#ifdef SYMMETRIX_ENABLE_METAL
#include "metal_m0_module.hpp"
#include "metal_r1_module.hpp"
#include "metal_view_registry.hpp"
#endif
#include "cblas.hpp"
#include "device_backend.hpp"
#include "mace_device_backend.hpp"
#include "kernel_launch_profile.hpp"
#include "host_dense_kernels.hpp"
#include "host_worker_blas.hpp"
#include "mace_h1_field_kernels.hpp"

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
#include "mace_kokkos_jit_plugin_detail.hpp"

namespace {

template <bool TransposeWeight, typename Precision, typename InputView,
          typename WeightView, typename OutputView>
void launch_host_h1_gemm(
    const char* label,
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_nodes,
    const int l_max,
    const int num_channels,
    const InputView input,
    const WeightView weight,
    const OutputView output)
{
#ifdef SYMMETRIX_ENABLE_METAL
    // Host fast path, compiled into the Metal build only.
    if (num_nodes == 0)
        return;
    if (execution_space.concurrency() == 1) {
        // With one host worker there is no node parallelism to preserve, so
        // each lm component becomes one GEMM over all nodes; the node-major
        // rows are strided by the input and output node pitch.
        Kokkos::Profiling::pushRegion(label);
        execution_space.fence();
        for (int l=0; l<=l_max; ++l)
            for (int lm=l*l; lm<(l+1)*(l+1); ++lm)
                symmetrix_blas_gemm<Precision>(
                    CblasRowMajor, CblasNoTrans,
                    TransposeWeight ? CblasTrans : CblasNoTrans,
                    num_nodes, num_channels, num_channels,
                    Precision(1), &input(0,lm,0),
                    static_cast<int>(input.stride(0)),
                    &weight(l,0,0), num_channels,
                    Precision(0), &output(0,lm,0),
                    static_cast<int>(output.stride(0)));
        Kokkos::Profiling::popRegion();
        return;
    }
#endif
    Kokkos::parallel_for(
        label,
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
            Kokkos::IndexType<std::size_t>>(
            execution_space, 0,
            static_cast<std::size_t>(num_nodes)*(l_max+1)),
        [=] (const std::size_t owner) {
            const std::size_t node = owner/(l_max+1);
            const int l = owner%(l_max+1);
            const int component_count = 2*l+1;
            symmetrix_blas_gemm<Precision>(
                CblasRowMajor, CblasNoTrans,
                TransposeWeight ? CblasTrans : CblasNoTrans,
                component_count, num_channels, num_channels,
                Precision(1), &input(node,l*l,0), num_channels,
                &weight(l,0,0), num_channels,
                Precision(0), &output(node,l*l,0), num_channels);
        });
}

}

template <typename Precision>
void MACEKokkos<Precision>::ensure_h1_affine_capacity(
    const int local_rows, const int graph_rows)
{
    if (!h1_affine_v4())
        return;
    const auto channels = static_cast<std::size_t>(num_channels);
    const auto local = static_cast<std::size_t>(std::max(local_rows, 0));
    const auto graph = static_cast<std::size_t>(std::max(graph_rows, 0));
    const bool local_fits = h1_affine_M0_scalar.extent(0) >= local
        && h1_affine_M0_scalar.extent(2) == channels
        && h1_affine_M0_direct_adj.extent(0) >= local
        && h1_affine_M0_direct_adj.extent(1) == channels;
    const bool graph_fits = graph == 0
        || (h1_affine_graph_M0_scalar.extent(0) >= graph
            && h1_affine_graph_M0_scalar.extent(1) == channels
            && h1_affine_graph_M0_direct_adj.extent(0) >= graph
            && h1_affine_graph_M0_direct_adj.extent(1) == channels);
    if (local_fits && graph_fits)
        return;
    // In-flight kernels may still read the old views.
    Kokkos::fence("Replace m0_composite H1 affine state");
    if (!local_fits) {
        const auto rows = std::max(local, h1_affine_M0_scalar.extent(0));
        h1_affine_M0_scalar = decltype(h1_affine_M0_scalar)(
            Kokkos::view_alloc(
                "MACE m0_composite scalar M0", Kokkos::WithoutInitializing),
            rows, 1, channels);
        h1_affine_M0_direct_adj = decltype(h1_affine_M0_direct_adj)(
            Kokkos::view_alloc(
                "MACE m0_composite direct M0 adjoint", Kokkos::WithoutInitializing),
            rows, channels);
    }
    if (!graph_fits) {
        const auto rows = std::max(graph, h1_affine_graph_M0_scalar.extent(0));
        h1_affine_graph_M0_scalar = decltype(h1_affine_graph_M0_scalar)(
            Kokkos::view_alloc(
                "MACE m0_composite graph scalar M0", Kokkos::WithoutInitializing),
            rows, channels);
        h1_affine_graph_M0_direct_adj = decltype(h1_affine_graph_M0_direct_adj)(
            Kokkos::view_alloc(
                "MACE m0_composite graph direct M0 adjoint",
                Kokkos::WithoutInitializing),
            rows, channels);
    }
}

template <typename Precision>
void MACEKokkos<Precision>::capture_h1_affine_M0_scalar(const int num_nodes)
{
    ensure_h1_affine_capacity(num_nodes);
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (num_nodes <= 0)
        return;
    Kokkos::deep_copy(
        execution_space, h1_affine_M0_direct_adj, Precision(0));
    h1_affine_direct_rows = 0;
    const int channels = num_channels;
    auto M0 = this->M0;
    auto scalar = this->h1_affine_M0_scalar;
    if (h1_affine_pre_linear_up()) {
        // Scalar pre-linear_up features M0 P0 (the residual is added in
        // add_H1_first_residual), summed in double.
        auto product = this->H1_product_weights;
        Kokkos::parallel_for(
            "MACEKokkos::capture_pre_linear_up_scalar",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, num_nodes*channels),
            KOKKOS_LAMBDA (const int ik) {
                const int i = ik / channels;
                const int k = ik % channels;
                double value = 0.0;
                for (int kp=0; kp<channels; ++kp)
                    value += static_cast<double>(M0(i,0,kp))
                        *static_cast<double>(product(0,kp,k));
                scalar(i,0,k) = static_cast<Precision>(value);
            });
        return;
    }
    Kokkos::parallel_for(
        "MACEKokkos::capture_m0_composite_scalar_M0",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num_nodes*channels),
        KOKKOS_LAMBDA (const int ik) {
            const int i = ik / channels;
            const int k = ik % channels;
            scalar(i,0,k) = M0(i,0,k);
        });
}

template <typename Precision>
void MACEKokkos<Precision>::add_h1_affine_direct_adjoint(const int num_nodes)
{
    // The H1 reverse may cover ghost / feature rows after the receivers; only
    // the first h1_affine_direct_rows rows (reverse_H2) carry a direct adjoint,
    // and an MPI rank may own no readout rows at all (zero rows: no-op).
    const int direct_rows = std::max(0, std::min(num_nodes, h1_affine_direct_rows));
    if (h1_affine_M0_direct_adj.extent(0) < static_cast<std::size_t>(direct_rows))
        throw std::logic_error(
            "The format-4 direct adjoint requires reverse_H2 for the same nodes first.");
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (direct_rows == 0)
        return;
    const int channels = num_channels;
    auto M0_adj = this->M0_adj;
    auto direct = this->h1_affine_M0_direct_adj;
    if (has_field_coupling) {
        // Pre-linear_up H1 adjoint (called after reverse_H1_linear_up); only the
        // rows whose readouts were evaluated carry a direct adjoint.
        auto H1_adj = this->H1_adj;
        const int rows = direct_rows;
        Kokkos::parallel_for(
            "MACEKokkos::add_pre_linear_up_direct_adjoint_field",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, rows*channels),
            KOKKOS_LAMBDA (const int ik) {
                const int i = ik / channels;
                const int k = ik % channels;
                H1_adj(i,0,k) = static_cast<Precision>(
                    static_cast<double>(H1_adj(i,0,k)) + direct(i,k));
            });
        complete_device_stage("MACEKokkos::add_pre_linear_up_direct_adjoint_field");
        return;
    }
    if (h1_affine_pre_linear_up()) {
        // M0_adj += P0 direct: the scalar input was M0 P0 + residual.
        auto product = this->H1_product_weights;
        Kokkos::parallel_for(
            "MACEKokkos::add_pre_linear_up_direct_adjoint",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, direct_rows*channels),
            KOKKOS_LAMBDA (const int ik) {
                const int i = ik / channels;
                const int kp = ik % channels;
                double value = static_cast<double>(M0_adj(i,0,kp));
                for (int k=0; k<channels; ++k)
                    value += static_cast<double>(product(0,kp,k))*direct(i,k);
                M0_adj(i,0,kp) = static_cast<Precision>(value);
            });
        complete_device_stage("MACEKokkos::add_pre_linear_up_direct_adjoint");
        return;
    }
    Kokkos::parallel_for(
        "MACEKokkos::add_m0_composite_direct_adjoint",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, direct_rows*channels),
        KOKKOS_LAMBDA (const int ik) {
            const int i = ik / channels;
            const int k = ik % channels;
            // One rounding of the sum: message part (fused reverse) + direct part.
            M0_adj(i,0,k) = static_cast<Precision>(
                static_cast<double>(M0_adj(i,0,k)) + direct(i,k));
        });
    complete_device_stage("MACEKokkos::add_m0_composite_direct_adjoint");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_H1(
    const int num_nodes)
{
    if (has_field_coupling)
        throw std::invalid_argument(
            "compute_H1 is the field-free H1 entry; a MACEField model is evaluated "
            "by compute_H1_product, the field coupling (compute_field_H1) and "
            "compute_H1_linear_up, as in compute_node_energies_forces_field.");
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    // Keep the trailing extents on a graph without receivers: M0 then has no
    // rows, and the R1 launch packet checks H1's trailing extents.
    if (H1.extent(0) < M0.extent(0)
            || H1.extent(1) < static_cast<std::size_t>(num_LM)
            || H1.extent(2) < static_cast<std::size_t>(num_channels))
        Kokkos::realloc(
            H1, std::max(H1.extent(0), M0.extent(0)), num_LM, num_channels);
    // m0_composite: retain the scalar M0 block before any adjoint reuses M0.
    if (h1_affine_v4())
        capture_h1_affine_M0_scalar(num_nodes);
#ifdef SYMMETRIX_ENABLE_METAL
    if constexpr (std::is_same_v<Precision, float>) {
        // The Metal M0 forward already wrote H1 in its submission.
        if (metal_m0_module
                && metal_m0_module->take_fused_linear(M0.data(), H1.data(), num_nodes)) {
            complete_device_stage("MACEKokkos::compute_H1");
            return;
        }
    }
#endif

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto H1 = this->H1;
    auto H1_weights = this->H1_weights;
    auto M0 = this->M0;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<false,Precision>(
                "Compute H1", execution_space, num_nodes, L_max,
                num_channels, M0, H1_weights, H1);
            complete_device_stage("MACEKokkos::compute_H1");
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "Compute H1 flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nn(
                        &M0(node,l*l,0), &H1_weights(l,0,0),
                        &H1(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            complete_device_stage("MACEKokkos::compute_H1");
            return;
        }
    }

    Kokkos::parallel_for("Compute H1",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto M0_il = Kokkos::subview(M0, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(H1_weights, l, Kokkos::ALL, Kokkos::ALL);
            auto H1_il = Kokkos::subview(H1, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, M0_il, W_il, 0.0, H1_il);
        });
    complete_device_stage("MACEKokkos::compute_H1");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_H1_product(
    const int num_nodes)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    // Keep the trailing extents on a graph without receivers: M0 then has no
    // rows, and the R1 launch packet checks H1's trailing extents.
    if (H1.extent(0) < M0.extent(0)
            || H1.extent(1) < static_cast<std::size_t>(num_LM)
            || H1.extent(2) < static_cast<std::size_t>(num_channels))
        Kokkos::realloc(
            H1, std::max(H1.extent(0), M0.extent(0)), num_LM, num_channels);
    // Format v4 consumes the original scalar M0 block for the affine
    // readout/skip path.  Field-coupled models use this product entry point
    // instead of compute_H1, so capture it here before H1 is overwritten.
    if (h1_affine_v4())
        capture_h1_affine_M0_scalar(num_nodes);

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto H1 = this->H1;
    auto H1_product_weights = this->H1_product_weights;
    auto M0 = this->M0;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<false,Precision>(
                "MACEKokkos::compute_H1_product", execution_space,
                num_nodes, L_max, num_channels,
                M0, H1_product_weights, H1);
            complete_device_stage("MACEKokkos::compute_H1_product");
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "MACEKokkos::compute_H1_product_flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nn(
                        &M0(node,l*l,0), &H1_product_weights(l,0,0),
                        &H1(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            complete_device_stage("MACEKokkos::compute_H1_product");
            return;
        }
    }

    Kokkos::parallel_for("MACEKokkos::compute_H1_product",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto M0_il = Kokkos::subview(M0, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(H1_product_weights, l, Kokkos::ALL, Kokkos::ALL);
            auto H1_il = Kokkos::subview(H1, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, M0_il, W_il, 0.0, H1_il);
        });
    complete_device_stage("MACEKokkos::compute_H1_product");
}

template <typename Precision>
void MACEKokkos<Precision>::add_H1_first_residual(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    const bool fused)
{
    if (!first_interaction_residual)
        return;
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    const auto num_LM = this->num_LM;
    const auto num_channels = this->num_channels;
    const auto H1 = this->H1;
    const auto residual = fused
        ? H1_first_residual_fused_weights
        : H1_first_residual_weights;
    Kokkos::parallel_for(
        "MACEKokkos::add_H1_first_residual",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0,
            static_cast<std::size_t>(num_nodes)*num_LM*num_channels),
        KOKKOS_LAMBDA (const std::size_t work) {
            const int k = work%num_channels;
            const std::size_t node_lm = work/num_channels;
            const int lm = node_lm%num_LM;
            const int node = node_lm/num_LM;
            H1(node,lm,k) += residual(node_types(node),lm,k);
        });
    if (fused && h1_affine_pre_linear_up()) {
        // Scalar pre-linear_up features M0 P0 + residual (format-4 maps' input).
        const auto scalar = h1_affine_M0_scalar;
        const auto unfused = H1_first_residual_weights;
        Kokkos::parallel_for(
            "MACEKokkos::add_H1_first_residual_pre_linear_up_scalar",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0,
                static_cast<std::size_t>(num_nodes)*num_channels),
            KOKKOS_LAMBDA (const std::size_t work) {
                const int k = work%num_channels;
                const int node = work/num_channels;
                scalar(node,0,k) += unfused(node_types(node),0,k);
            });
    }
    complete_device_stage("MACEKokkos::add_H1_first_residual");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_H1_linear_up(
    const int num_nodes)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (H1_pre_linear_up.extent(0) < H1.extent(0))
        Kokkos::realloc(H1_pre_linear_up, H1.extent(0), H1.extent(1), H1.extent(2));
    Kokkos::deep_copy(execution_space, H1_pre_linear_up, H1);
    if (h1_affine_v4() && has_field_coupling) {
        // Field-coupled pre-linear_up scalar block: input of the format-4 maps.
        ensure_h1_affine_capacity(num_nodes);
        Kokkos::deep_copy(
            execution_space, h1_affine_M0_direct_adj, Precision(0));
        h1_affine_direct_rows = 0;
        const int channels = num_channels;
        const auto source = H1_pre_linear_up;
        const auto scalar = h1_affine_M0_scalar;
        Kokkos::parallel_for(
            "MACEKokkos::capture_pre_linear_up_field_scalar",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                execution_space, 0, num_nodes*channels),
            KOKKOS_LAMBDA (const int ik) {
                const int i = ik / channels;
                const int k = ik % channels;
                scalar(i,0,k) = source(i,0,k);
            });
    }

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto H1 = this->H1;
    auto H1_pre_linear_up = this->H1_pre_linear_up;
    auto H1_linear_up_weights = this->H1_linear_up_weights;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<false,Precision>(
                "MACEKokkos::compute_H1_linear_up", execution_space,
                num_nodes, L_max, num_channels,
                H1_pre_linear_up, H1_linear_up_weights, H1);
            complete_device_stage("MACEKokkos::compute_H1_linear_up");
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "MACEKokkos::compute_H1_linear_up_flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nn(
                        &H1_pre_linear_up(node,l*l,0),
                        &H1_linear_up_weights(l,0,0),
                        &H1(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            complete_device_stage("MACEKokkos::compute_H1_linear_up");
            return;
        }
    }

    Kokkos::parallel_for("MACEKokkos::compute_H1_linear_up",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto H1_in_il = Kokkos::subview(H1_pre_linear_up, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(H1_linear_up_weights, l, Kokkos::ALL, Kokkos::ALL);
            auto H1_il = Kokkos::subview(H1, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, H1_in_il, W_il, 0.0, H1_il);
        });
    complete_device_stage("MACEKokkos::compute_H1_linear_up");
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_H1(
    const int num_nodes)
{
    reverse_H1_fused(num_nodes);
    if (h1_affine_v4())
        add_h1_affine_direct_adjoint(num_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_H1_fused(
    const int num_nodes)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    ensure_mh0_m0_adjoint_capacity();

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto M0_adj = this->M0_adj;
    auto H1_weights = this->H1_weights;
    auto H1_weights_trans = this->H1_weights_trans;
    auto H1_adj = this->H1_adj;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<true,Precision>(
                "Reverse H1", execution_space, num_nodes, L_max,
                num_channels, H1_adj, H1_weights, M0_adj);
            complete_device_stage("MACEKokkos::reverse_H1");
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "Reverse H1 flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nt(
                        &H1_adj(node,l*l,0), &H1_weights(l,0,0),
                        &M0_adj(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            complete_device_stage("MACEKokkos::reverse_H1");
            return;
        }
    }

    Kokkos::parallel_for("Reverse H1",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto H1_adj_il = Kokkos::subview(H1_adj, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(
                H1_weights_trans, l, Kokkos::ALL, Kokkos::ALL);
            auto M0_adj_il = Kokkos::subview(M0_adj, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, H1_adj_il, W_il, 0.0, M0_adj_il);
        });
    complete_device_stage("MACEKokkos::reverse_H1");
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_H1_linear_up(
    const int num_nodes)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (H1_pre_linear_up.extent(0) < H1.extent(0))
        throw std::runtime_error("MACEKokkos::reverse_H1_linear_up requires saved pre-linear-up H1.");

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto H1_adj = this->H1_adj;
    auto H1_linear_up_weights = this->H1_linear_up_weights;
    auto H1_pre_linear_up = this->H1_pre_linear_up;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<true,Precision>(
                "MACEKokkos::reverse_H1_linear_up", execution_space,
                num_nodes, L_max, num_channels,
                H1_adj, H1_linear_up_weights, H1_pre_linear_up);
            Kokkos::deep_copy(execution_space, H1_adj, H1_pre_linear_up);
            complete_device_stage("MACEKokkos::reverse_H1_linear_up");
            if (h1_affine_v4())
                add_h1_affine_direct_adjoint(num_nodes);
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "MACEKokkos::reverse_H1_linear_up_flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nt(
                        &H1_adj(node,l*l,0),
                        &H1_linear_up_weights(l,0,0),
                        &H1_pre_linear_up(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            Kokkos::deep_copy(execution_space, H1_adj, H1_pre_linear_up);
            complete_device_stage("MACEKokkos::reverse_H1_linear_up");
            if (h1_affine_v4())
                add_h1_affine_direct_adjoint(num_nodes);
            return;
        }
    }

    Kokkos::parallel_for("MACEKokkos::reverse_H1_linear_up",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto H1_adj_il = Kokkos::subview(H1_adj, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(H1_linear_up_weights, l, Kokkos::ALL, Kokkos::ALL);
            auto H1_pre_adj_il = Kokkos::subview(H1_pre_linear_up, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::Transpose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, H1_adj_il, W_il, 0.0, H1_pre_adj_il);
        });
    Kokkos::deep_copy(execution_space, H1_adj, H1_pre_linear_up);
    complete_device_stage("MACEKokkos::reverse_H1_linear_up");
    if (h1_affine_v4())
        add_h1_affine_direct_adjoint(num_nodes);
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_H1_product(
    const int num_nodes)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    ensure_mh0_m0_adjoint_capacity();

    auto L_max = this->L_max;
    const int channels = num_channels;
    auto M0_adj = this->M0_adj;
    auto H1_product_weights = this->H1_product_weights;
    auto H1_adj = this->H1_adj;

    if constexpr (std::is_same_v<
            typename Kokkos::DefaultExecutionSpace::memory_space,
            Kokkos::HostSpace>) {
        if (symmetrix::host_worker_cblas_enabled()
                && !symmetrix::host_dense_backend_overrides_cblas()) {
            launch_host_h1_gemm<true,Precision>(
                "MACEKokkos::reverse_H1_product", execution_space,
                num_nodes, L_max, num_channels,
                H1_adj, H1_product_weights, M0_adj);
            complete_device_stage("MACEKokkos::reverse_H1_product");
            return;
        }
        if (symmetrix::host_flat_dense_enabled()) {
            Kokkos::parallel_for(
                "MACEKokkos::reverse_H1_product_flat",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                    Kokkos::IndexType<std::size_t>>(
                    execution_space, 0,
                    static_cast<std::size_t>(num_nodes)*(L_max+1)),
                [=] (const std::size_t owner) {
                    const std::size_t node = owner/(L_max+1);
                    const int l = owner%(L_max+1);
                    symmetrix::host_dense_gemm_nt(
                        &H1_adj(node,l*l,0),
                        &H1_product_weights(l,0,0),
                        &M0_adj(node,l*l,0), 2*l+1,
                        channels, channels);
                });
            complete_device_stage("MACEKokkos::reverse_H1_product");
            return;
        }
    }

    Kokkos::parallel_for("MACEKokkos::reverse_H1_product",
        Kokkos::TeamPolicy<>(
            execution_space, num_nodes*(L_max+1),
            Kokkos::AUTO, Kokkos::AUTO),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank() / (L_max+1);
            const int l = team_member.league_rank() % (L_max+1);
            auto H1_adj_il = Kokkos::subview(H1_adj, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            auto W_il = Kokkos::subview(H1_product_weights, l, Kokkos::ALL, Kokkos::ALL);
            auto M0_adj_il = Kokkos::subview(M0_adj, i, Kokkos::make_pair(l*l, l*(l+2)+1), Kokkos::ALL);
            KokkosBatched::TeamGemm<Kokkos::TeamPolicy<>::member_type,
                                    KokkosBatched::Trans::NoTranspose,
                                    KokkosBatched::Trans::Transpose,
                                    KokkosBatched::Algo::Gemm::Unblocked>
                ::invoke(team_member, 1.0, H1_adj_il, W_il, 0.0, M0_adj_il);
        });
    complete_device_stage("MACEKokkos::reverse_H1_product");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_field_H1(
    const int num_nodes,
    Kokkos::View<const double*> electric_field)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (!has_field_coupling)
        return;

    if (electric_field.size() != 3 && electric_field.size() != 3*num_nodes)
        throw std::runtime_error("MACEField electric_field must have shape (3,) or (num_nodes, 3).");
    if (H1.extent(0) < num_nodes || H1.extent(1) != num_LM || H1.extent(2) != num_channels)
        throw std::runtime_error("MACEField H1 buffer size does not match num_nodes.");

    if (H1_pre_field.extent(0) < H1.extent(0))
        Kokkos::realloc(H1_pre_field, H1.extent(0), H1.extent(1), H1.extent(2));
    Kokkos::deep_copy(execution_space, H1_pre_field, H1);

    const int channels = num_channels;
    symmetrix::mace_h1::field_H1_compose<Precision>(
        execution_space, num_nodes, L_max, channels,
        symmetrix::mace_h1::H1NodeMajorIndex<Precision>{
            H1_pre_field.data(), num_LM, channels},
        symmetrix::mace_h1::H1NodeMajorIndex<Precision>{
            H1.data(), num_LM, channels},
        electric_field,
        symmetrix::mace_h1::FieldCouplingTables<Precision>{
            .field_entry_input_lm = field_entry_input_lm,
            .field_entry_component = field_entry_component,
            .field_entry_output_lm = field_entry_output_lm,
            .field_entry_path = field_entry_path,
            .field_component_entry_offsets = field_component_entry_offsets,
            .field_component_entries = field_component_entries,
            .field_entry_coefficient = field_entry_coefficient,
            .num_field_angular_entries = num_field_angular_entries},
        symmetrix::mace_h1::FieldPathTables<Precision>{
            .field_path_matrix = field_path_matrix,
            .field_path_up_matrix = field_path_up_matrix,
            .num_field_paths = num_field_paths});
    complete_device_stage("MACEKokkos::compute_field_H1");
}

template <typename Precision>
void MACEKokkos<Precision>::reverse_field_H1(
    const int num_nodes,
    Kokkos::View<const double*> electric_field)
{
    const auto execution_space = use_factorized_async_inference()
        ? factorized_execution_space : Kokkos::DefaultExecutionSpace();
    if (!has_field_coupling)
        return;

    if (electric_field.size() != 3
        && electric_field.size() != 3*static_cast<std::size_t>(num_nodes))
        throw std::runtime_error("MACEField electric_field must have shape (3,) or (num_nodes, 3).");
    if (H1_adj.extent(0) < num_nodes || H1_pre_field.extent(0) < num_nodes)
        throw std::runtime_error("MACEField reverse_field_H1 requires H1_adj and saved pre-field H1 buffers.");

    const int channels = num_channels;
    // The node-major index below reproduces H1_adj's LayoutRight addressing, so
    // its trailing extents must be the model's, not merely large enough.
    if (H1_adj.extent(1) != static_cast<std::size_t>(num_LM)
        || H1_adj.extent(2) != static_cast<std::size_t>(channels))
        throw std::runtime_error(
            "MACEField reverse_field_H1 requires H1_adj shape (num_nodes, num_LM, num_channels).");

    if (this->electric_field_adj.size() != electric_field.size())
        Kokkos::realloc(this->electric_field_adj, electric_field.size());
    auto electric_field_adj = this->electric_field_adj;

    if (field_H1_pre_adj.extent(0) < num_nodes
        || field_H1_pre_adj.extent(1) != static_cast<std::size_t>(num_LM)
        || field_H1_pre_adj.extent(2) != static_cast<std::size_t>(channels))
        Kokkos::realloc(field_H1_pre_adj, num_nodes, num_LM, channels);

    auto H1_pre_adj = this->field_H1_pre_adj;
    const bool global_field = electric_field.size() == 3;
    int persistent_blocks = 0;
    symmetrix::mace_h1::H1AccumulatorAlias<double> global_partial;
    Kokkos::View<double***, Kokkos::LayoutRight> scratch;
    #if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (global_field && use_gpu_field_h1_reverse()) {
        const std::size_t input_count =
            static_cast<std::size_t>(num_nodes)*num_LM*channels;
        const std::size_t required_blocks =
            (input_count+symmetrix::mace_h1::field_h1_threads_per_block-1)
            /symmetrix::mace_h1::field_h1_threads_per_block;
        persistent_blocks = resolve_execution_persistent_blocks(
            symmetrix::execution::field_h1_reverse_id,
            execution_space, required_blocks, "field_h1_reverse");
        if (persistent_blocks <= 0)
            throw std::runtime_error(
                "MACEField H1 reverse has no compatible GPU launch profile.");
        const std::size_t partial_count =
            static_cast<std::size_t>(persistent_blocks)
            *symmetrix::mace_h1::field_h1_threads_per_block
            /symmetrix::mace_h1::field_h1_wave_size;
        if (field_H1_global_partial.extent(0) < partial_count)
            Kokkos::realloc(
                Kokkos::WithoutInitializing,
                field_H1_global_partial, partial_count, 3);
        // The persistent partial sums are double and two-dimensional; the kernel
        // takes an unmanaged rank-3 LayoutRight alias over the same memory.
        global_partial = symmetrix::mace_h1::H1AccumulatorAlias<double>(
            field_H1_global_partial.data(), partial_count, 3, 1);
    }
    #endif
    if (!global_field)
        scratch = Kokkos::View<double***, Kokkos::LayoutRight>(
            "MACEField node field adjoint", num_nodes, 3, 1);

    symmetrix::mace_h1::field_H1_reverse<Precision>(
        execution_space, num_nodes, L_max, channels,
        symmetrix::mace_h1::H1NodeMajorIndex<Precision>{
            H1_pre_field.data(), num_LM, channels},
        symmetrix::mace_h1::H1NodeMajorIndex<Precision>{
            H1_adj.data(), num_LM, channels},
        symmetrix::mace_h1::H1NodeMajorIndex<Precision>{
            H1_pre_adj.data(), num_LM, channels},
        electric_field,
        symmetrix::mace_h1::FieldCouplingTables<Precision>{
            .field_entry_input_lm = field_entry_input_lm,
            .field_entry_component = field_entry_component,
            .field_entry_output_lm = field_entry_output_lm,
            .field_entry_path = field_entry_path,
            .field_component_entry_offsets = field_component_entry_offsets,
            .field_component_entries = field_component_entries,
            .field_entry_coefficient = field_entry_coefficient,
            .num_field_angular_entries = num_field_angular_entries},
        symmetrix::mace_h1::FieldPathTables<Precision>{
            .field_path_matrix = field_path_matrix,
            .field_path_up_matrix = field_path_up_matrix,
            .num_field_paths = num_field_paths},
        electric_field_adj, global_partial, scratch, persistent_blocks);
    complete_device_stage("MACEKokkos::reverse_field_H1");
}

template <typename Precision>
void MACEKokkos<Precision>::compute_Phi1_streamed_jit(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const double*> r)
{
    if (!use_factorized_direct_inference())
        throw std::logic_error(
            "Generated Execution R1 forward was called without an admitted artifact.");
    const bool receiver_local_phi1 = use_receiver_local_phi1();
    const bool channel_tiled_phi1 = use_channel_tiled_phi1();
    if (receiver_local_phi1) {
        ensure_mh0_a1_forward_capacity(num_nodes);
        dPhi1 = decltype(dPhi1)();
        Phi1 = decltype(Phi1)();
    } else if (channel_tiled_phi1) {
        ensure_mh0_a1_forward_capacity(num_nodes);
        ensure_mh0_phi1_forward_capacity(num_nodes, phi1_channel_tile_size);
    } else
        ensure_mh0_phi1_forward_capacity(num_nodes, num_channels);

    // Runtime rollback may have populated this capacity in an earlier evaluation.
    Phi1r = decltype(Phi1r)();

    {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
        if (jit_device_plugin_ready()) {
            if constexpr (!device_execution_space<
                    Kokkos::DefaultExecutionSpace>) {
                throw std::runtime_error(
                    "Execution device plugins require device execution.");
            } else {
#endif
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
                static_assert(std::is_same_v<int,std::int32_t>);
                require_execution_device_packet(num_nodes >= 0, "negative node count");
                require_execution_device_packet(
                    neigh_indices.extent(0)
                        <= static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()),
                    "edge count exceeds the CUDA ABI");
                const int num_edges = static_cast<int>(neigh_indices.extent(0));
                const int channels = num_channels;
                const auto radial = make_execution_device_radial_spline(radial_1);
                const int expected_edge_types =
                    num_active_types*(num_active_types+1)/2;
                const int expected_functions =
                    static_cast<int>(Phi1_l.extent(0))*channels;

                if (receiver_local_phi1) {
                    require_execution_device_packet(
                        node_types.extent(0) >= static_cast<std::size_t>(num_nodes)
                            && num_neigh.extent(0)
                                >= static_cast<std::size_t>(num_nodes)
                            && streamed_first_neigh.extent(0)
                                >= static_cast<std::size_t>(num_nodes)
                            && H1.extent(0) >= static_cast<std::size_t>(num_nodes)
                            && A1.extent(0) >= static_cast<std::size_t>(num_nodes),
                        "projected R1 node tensor extent is too small");
                    require_execution_device_packet(
                        execution_a1_projection_weights.data() != nullptr
                            && A1.span_is_contiguous(),
                        "projected R1 weights or output storage is invalid");
                    const ExecutionDeviceR1ProjectedForwardArgs args {
                        sizeof(ExecutionDeviceR1ProjectedForwardArgs),
                        static_cast<std::uint32_t>(num_active_types),
                        num_nodes,
                        num_edges,
                        reinterpret_cast<const std::int32_t*>(node_types.data()),
                        reinterpret_cast<const std::int32_t*>(num_neigh.data()),
                        reinterpret_cast<const std::int32_t*>(
                            streamed_first_neigh.data()),
                        reinterpret_cast<const std::int32_t*>(neigh_indices.data()),
                        reinterpret_cast<const std::int32_t*>(neigh_types.data()),
                        reinterpret_cast<const std::int32_t*>(type_to_active.data()),
                        r.data(),
                        radial,
                        Y.data(),
                        H1.data(),
                        execution_a1_projection_weights.data(),
                        A1.data(),
                        r_cut,
                        alchemical_edge_weights.data()};
                    const int persistent_blocks =
                        resolve_jit_device_plugin_persistent_blocks(
                            *jit_device_plugin,
                            factorized_execution_space,
                            static_cast<std::size_t>(num_nodes),
                            "r1_projected_forward");
                    ExecutionDeviceBackend::DeviceGuard device_guard(
                        ExecutionDeviceBackend::device_ordinal(
                            factorized_execution_space));
                    ExecutionDeviceBackend::check_status(
                        jit_device_plugin->launch_r1_projected_forward(
                            &args,
                            reinterpret_cast<void*>(
                                ExecutionDeviceBackend::native_stream(
                                    factorized_execution_space)),
                            persistent_blocks),
                        "Launching the projected R1 forward module");
                    factorized_jit_launch_count += 1;
                    factorized_jit_forward_launch_count += 1;
                    return;
                }

                if (channel_tiled_phi1) {
                    require_execution_device_packet(
                        radial.edge_types == static_cast<std::uint32_t>(
                            expected_edge_types)
                            && radial.functions == static_cast<std::uint32_t>(
                                expected_functions)
                            && radial.intervals > 0 && radial.h > 0.0
                            && std::isfinite(r_cut) && r_cut > 0.0
                            && radial.coefficients != nullptr,
                        "tiled R1 radial spline storage is invalid");
                    require_execution_device_packet(
                        node_types.extent(0) >= static_cast<std::size_t>(num_nodes)
                            && num_neigh.extent(0)
                                >= static_cast<std::size_t>(num_nodes)
                            && streamed_first_neigh.extent(0)
                                >= static_cast<std::size_t>(num_nodes)
                            && H1.extent(0) >= static_cast<std::size_t>(num_nodes)
                            && Phi1.extent(0)
                                >= static_cast<std::size_t>(num_nodes)
                            && Phi1.extent_int(1) == num_lme
                            && Phi1.extent_int(2) == phi1_channel_tile_size,
                        "tiled R1 node tensor shape is inconsistent");
                    require_execution_device_packet(
                        Phi1.span_is_contiguous() && A1.span_is_contiguous(),
                        "tiled R1 storage is not contiguous");
                    const int persistent_blocks =
                        resolve_jit_device_plugin_persistent_blocks(
                            *jit_device_plugin,
                            factorized_execution_space,
                            static_cast<std::size_t>(num_nodes)
                                *phi1_channel_tile_size,
                            "r1_tiled_forward");
                    ExecutionDeviceBackend::DeviceGuard device_guard(
                        ExecutionDeviceBackend::device_ordinal(
                            factorized_execution_space));
                    for (int channel_begin=0; channel_begin<channels;
                         channel_begin += phi1_channel_tile_size) {
                        const int channel_count = std::min(
                            phi1_channel_tile_size, channels-channel_begin);
                        const ExecutionDeviceR1TiledForwardArgs args {
                            sizeof(ExecutionDeviceR1TiledForwardArgs),
                            static_cast<std::uint32_t>(num_active_types),
                            static_cast<std::uint32_t>(channel_begin),
                            static_cast<std::uint32_t>(channel_count),
                            num_nodes,
                            num_edges,
                            reinterpret_cast<const std::int32_t*>(node_types.data()),
                            reinterpret_cast<const std::int32_t*>(num_neigh.data()),
                            reinterpret_cast<const std::int32_t*>(
                                streamed_first_neigh.data()),
                            reinterpret_cast<const std::int32_t*>(
                                neigh_indices.data()),
                            reinterpret_cast<const std::int32_t*>(
                                neigh_types.data()),
                            reinterpret_cast<const std::int32_t*>(
                                type_to_active.data()),
                            r.data(),
                            radial,
                            Y.data(),
                            H1.data(),
                            Phi1.data(),
                            r_cut,
                            alchemical_edge_weights.data()};
                        ExecutionDeviceBackend::check_status(
                            jit_device_plugin->launch_r1_tiled_forward(
                                &args,
                                reinterpret_cast<void*>(
                                    ExecutionDeviceBackend::native_stream(
                                        factorized_execution_space)),
                                persistent_blocks),
                            "Launching the tiled R1 forward module");
                        compute_A1_channel_tile(num_nodes, channel_begin);
                        factorized_jit_launch_count += 1;
                        factorized_jit_forward_launch_count += 1;
                    }
                    return;
                }

                require_execution_device_packet(
                    radial.edge_types == static_cast<std::uint32_t>(
                        expected_edge_types),
                    "radial edge-type extent does not match active types");
                require_execution_device_packet(
                    radial.functions == static_cast<std::uint32_t>(
                        expected_functions),
                    "radial function extent does not match R1 paths");
                require_execution_device_packet(
                    radial.intervals > 0 && radial.h > 0.0
                        && std::isfinite(r_cut) && r_cut > 0.0
                        && radial.coefficients != nullptr,
                    "radial spline storage is invalid");
                require_execution_device_packet(
                    node_types.extent(0) >= static_cast<std::size_t>(num_nodes)
                        && num_neigh.extent(0)
                            >= static_cast<std::size_t>(num_nodes)
                        && streamed_first_neigh.extent(0)
                            >= static_cast<std::size_t>(num_nodes)
                        && H1.extent(0) >= static_cast<std::size_t>(num_nodes)
                        && Phi1.extent(0)
                            >= static_cast<std::size_t>(num_nodes),
                    "node tensor extent is too small");
                require_execution_device_packet(
                    neigh_types.extent(0) >= static_cast<std::size_t>(num_edges)
                        && r.extent(0) >= static_cast<std::size_t>(num_edges),
                    "edge tensor extent is too small");
                require_execution_device_packet(
                    type_to_active.extent(0)
                        >= static_cast<std::size_t>(num_elements),
                    "type map extent is too small");
                require_execution_device_packet(
                    Y.extent(0) >= static_cast<std::size_t>(num_edges)*num_lm
                        && H1.extent(1)
                            >= static_cast<std::size_t>(num_LM)
                        && H1.extent(2)
                            >= static_cast<std::size_t>(channels)
                        && Phi1.extent(1)
                            >= static_cast<std::size_t>(num_lme)
                        && Phi1.extent(2)
                            >= static_cast<std::size_t>(channels),
                    "R1 tensor shape is inconsistent with the plugin contract");
                require_execution_device_packet(
                    num_nodes == 0
                        || (node_types.data() != nullptr
                            && num_neigh.data() != nullptr
                            && streamed_first_neigh.data() != nullptr
                            && type_to_active.data() != nullptr
                            && H1.data() != nullptr
                            && Phi1.data() != nullptr),
                    "required node tensor pointer is null");
                require_execution_device_packet(
                    num_edges == 0
                        || (neigh_indices.data() != nullptr
                            && neigh_types.data() != nullptr
                            && r.data() != nullptr
                            && Y.data() != nullptr),
                    "required edge tensor pointer is null");
                require_execution_device_packet(
                    node_types.span_is_contiguous()
                        && num_neigh.span_is_contiguous()
                        && streamed_first_neigh.span_is_contiguous()
                        && neigh_indices.span_is_contiguous()
                        && neigh_types.span_is_contiguous()
                        && type_to_active.span_is_contiguous()
                        && r.span_is_contiguous()
                        && Y.span_is_contiguous()
                        && H1.span_is_contiguous()
                        && Phi1.span_is_contiguous(),
                    "tensor storage is not contiguous");

                const ExecutionDeviceR1ForwardArgs args {
                    sizeof(ExecutionDeviceR1ForwardArgs),
                    static_cast<std::uint32_t>(num_active_types),
                    num_nodes,
                    num_edges,
                    reinterpret_cast<const std::int32_t*>(node_types.data()),
                    reinterpret_cast<const std::int32_t*>(num_neigh.data()),
                    reinterpret_cast<const std::int32_t*>(
                        streamed_first_neigh.data()),
                    reinterpret_cast<const std::int32_t*>(neigh_indices.data()),
                    reinterpret_cast<const std::int32_t*>(neigh_types.data()),
                    reinterpret_cast<const std::int32_t*>(type_to_active.data()),
                    r.data(),
                    radial,
                    Y.data(),
                    H1.data(),
                    Phi1.data(),
                    r_cut,
                    alchemical_edge_weights.data()};
                const int persistent_blocks =
                    resolve_jit_device_plugin_persistent_blocks(
                        *jit_device_plugin,
                        factorized_execution_space,
                        static_cast<std::size_t>(num_nodes)*num_channels,
                        "r1_forward");
                ExecutionDeviceBackend::DeviceGuard device_guard(
                    ExecutionDeviceBackend::device_ordinal(
                        factorized_execution_space));
                ExecutionDeviceBackend::check_status(
                    jit_device_plugin->launch_r1_forward(
                        &args,
                        reinterpret_cast<void*>(
                            ExecutionDeviceBackend::native_stream(
                                factorized_execution_space)),
                        persistent_blocks),
                    "Launching the Execution device R1 forward plugin");
                factorized_jit_launch_count += 1;
                factorized_jit_forward_launch_count += 1;
                return;
            }
        }
#endif
        if (jit_host_plugin_ready()) {
            if constexpr (!std::is_same_v<
                typename Kokkos::DefaultExecutionSpace::memory_space,
                Kokkos::HostSpace>) {
                throw std::runtime_error(
                    "Execution host plugins require host execution.");
            } else {
                static_assert(std::is_same_v<int,std::int32_t>);
                const int num_edges = static_cast<int>(neigh_indices.extent(0));
                const int channels = num_channels;
                const auto radial = make_execution_host_radial_spline(radial_1);
                const int expected_edge_types =
                    num_active_types*(num_active_types+1)/2;
                const int expected_functions =
                    static_cast<int>(Phi1_l.extent(0))*channels;

                require_execution_host_packet(num_nodes >= 0, "negative node count");
                require_execution_host_packet(
                    num_edges >= 0, "edge count exceeds the host ABI");
                require_execution_host_packet(
                    radial.edge_types == static_cast<std::uint32_t>(
                        expected_edge_types),
                    "radial edge-type extent does not match active types");
                require_execution_host_packet(
                    radial.functions == static_cast<std::uint32_t>(
                        expected_functions),
                    "radial function extent does not match R1 paths");
                require_execution_host_packet(
                    radial.intervals > 0 && radial.h > 0.0
                        && std::isfinite(r_cut) && r_cut > 0.0
                        && radial.coefficients != nullptr,
                    "radial spline storage is invalid");
                require_execution_host_packet(
                    node_types.extent(0) >= static_cast<std::size_t>(num_nodes)
                        && num_neigh.extent(0)
                            >= static_cast<std::size_t>(num_nodes)
                        && streamed_first_neigh.extent(0)
                            >= static_cast<std::size_t>(num_nodes)
                        && H1.extent(0) >= static_cast<std::size_t>(num_nodes)
                        && Phi1.extent(0)
                            >= static_cast<std::size_t>(num_nodes),
                    "node tensor extent is too small");
                require_execution_host_packet(
                    neigh_types.extent(0) >= static_cast<std::size_t>(num_edges)
                        && r.extent(0) >= static_cast<std::size_t>(num_edges),
                    "edge tensor extent is too small");
                require_execution_host_packet(
                    type_to_active.extent(0)
                        >= static_cast<std::size_t>(num_elements),
                    "type map extent is too small");
                require_execution_host_packet(
                    Y.extent(0) >= static_cast<std::size_t>(num_edges)*num_lm
                        && H1.extent(1)
                            >= static_cast<std::size_t>(num_LM)
                        && H1.extent(2)
                            >= static_cast<std::size_t>(channels)
                        && Phi1.extent(1)
                            >= static_cast<std::size_t>(num_lme)
                        && Phi1.extent(2)
                            >= static_cast<std::size_t>(channels),
                    "R1 tensor shape is inconsistent with the plugin contract");
                require_execution_host_packet(
                    num_nodes == 0
                        || (node_types.data() != nullptr
                            && num_neigh.data() != nullptr
                            && streamed_first_neigh.data() != nullptr
                            && type_to_active.data() != nullptr
                            && H1.data() != nullptr
                            && Phi1.data() != nullptr),
                    "required node tensor pointer is null");
                require_execution_host_packet(
                    num_edges == 0
                        || (neigh_indices.data() != nullptr
                            && neigh_types.data() != nullptr
                            && r.data() != nullptr
                            && Y.data() != nullptr),
                    "required edge tensor pointer is null");
                require_execution_host_packet(
                    node_types.span_is_contiguous()
                        && num_neigh.span_is_contiguous()
                        && streamed_first_neigh.span_is_contiguous()
                        && neigh_indices.span_is_contiguous()
                        && neigh_types.span_is_contiguous()
                        && type_to_active.span_is_contiguous()
                        && r.span_is_contiguous()
                        && Y.span_is_contiguous()
                        && H1.span_is_contiguous()
                        && Phi1.span_is_contiguous(),
                    "tensor storage is not contiguous");

                const SymmetrixJitHostR1ForwardArgsV2 args {
                    sizeof(SymmetrixJitHostR1ForwardArgsV2),
                    static_cast<std::uint32_t>(num_active_types),
                    num_nodes,
                    num_edges,
                    reinterpret_cast<const std::int32_t*>(node_types.data()),
                    reinterpret_cast<const std::int32_t*>(num_neigh.data()),
                    reinterpret_cast<const std::int32_t*>(
                        streamed_first_neigh.data()),
                    reinterpret_cast<const std::int32_t*>(neigh_indices.data()),
                    reinterpret_cast<const std::int32_t*>(neigh_types.data()),
                    reinterpret_cast<const std::int32_t*>(type_to_active.data()),
                    r.data(),
                    radial,
                    Y.data(),
                    H1.data(),
                    Phi1.data(),
                    r_cut,
                    alchemical_edge_weights.data()};
#ifdef SYMMETRIX_ENABLE_METAL
                if constexpr (std::is_same_v<Precision, float>) {
                    if (metal_r1_module) {
                        metal_views->map(Y);
                        metal_views->map(H1);
                        metal_views->map(Phi1);
                        // Fuse the A1 GEMMs that compute_A1 would launch next.
                        symmetrix::execution::metal::MetalA1Request a1_request;
                        bool fuse_a1 = !use_receiver_local_phi1()
                            && !use_channel_tiled_phi1()
                            && metal_a1_layout(&a1_request.layout)
                            && Phi1.span_is_contiguous();
                        if (fuse_a1) {
                            ensure_mh0_a1_forward_capacity(num_nodes);
                            fuse_a1 = A1.span_is_contiguous()
                                && A1.extent(0) >= static_cast<std::size_t>(num_nodes);
                        }
                        if (fuse_a1) {
                            metal_views->map(A1);
                            a1_request.a1 = A1.data();
                        }
                        metal_r1_module->forward(args, {
                            node_types.extent(0),
                            type_to_active.extent(0),
                            H1.extent(0)}, fuse_a1 ? &a1_request : nullptr);
                        factorized_jit_launch_count += 1;
                        factorized_jit_forward_launch_count += 1;
                        return;
                    }
                }
#endif
                const auto owner =
                    jit_host_plugin->descriptor_v2().r1_forward_owner;
                constexpr int forward_channel_tile = 16;
                const int forward_channel_tiles =
                    (channels+forward_channel_tile-1)/forward_channel_tile;
                Kokkos::parallel_for(
                    "ExecutionHostPlugin::r1_forward",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
                        factorized_execution_space, 0,
                        num_nodes*forward_channel_tiles),
                    [=] (const int flat) {
                        owner(
                            &args,
                            flat/forward_channel_tiles,
                            (flat%forward_channel_tiles)*forward_channel_tile);
                    });
                factorized_jit_launch_count += 1;
                factorized_jit_forward_launch_count += 1;
                return;
            }
        }
        throw std::runtime_error(
            "Execution R1 JIT forward selected without a loaded plugin.");
    }
    throw std::runtime_error(
        "Execution R1 JIT forward requires a loaded plugin.");
}

template class MACEKokkos<float>;
template class MACEKokkos<double>;
