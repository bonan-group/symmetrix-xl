#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "tools_kokkos.hpp"

#include "zbl_kokkos.hpp"

// The raw warp kernels below are compiled only for the accelerator
// backends; keep their runtime headers equally guarded.
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif
#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

ZBLKokkos::ZBLKokkos()
{
}

ZBLKokkos::ZBLKokkos(
        double a_exp,
        double a_prefactor,
        std::vector<double> c,
        std::vector<double> covalent_radii,
        int p)
    : envelope_coefficient_0((p + 1.0) * (p + 2.0) / 2.0),
      envelope_coefficient_1(p * (p + 2.0)),
      envelope_coefficient_2(p * (p + 1.0) / 2.0),
      pair_dimension(covalent_radii.size()),
      p(p)
{
    if (c.size() != 4)
        throw std::invalid_argument("ZBL requires four screening coefficients");
    if (covalent_radii.empty())
        throw std::invalid_argument("ZBL requires at least one covalent radius");
    if (a_prefactor <= 0.0)
        throw std::invalid_argument("ZBL screening prefactor must be positive");
    if (p < 1)
        throw std::invalid_argument("ZBL envelope power must be positive");
    c_0 = c[0];
    c_1 = c[1];
    c_2 = c[2];
    c_3 = c[3];
    const std::size_t pair_count =
        covalent_radii.size() * covalent_radii.size();
    std::vector<double> inverse_a(pair_count);
    std::vector<double> prefactor(pair_count);
    std::vector<double> cutoff(pair_count);
    for (std::size_t Z_u=0; Z_u<covalent_radii.size(); ++Z_u) {
        for (std::size_t Z_v=0; Z_v<covalent_radii.size(); ++Z_v) {
            const std::size_t pair = Z_u*covalent_radii.size() + Z_v;
            const double denominator =
                std::pow(static_cast<double>(Z_u), a_exp)
                + std::pow(static_cast<double>(Z_v), a_exp);
            inverse_a[pair] = denominator / (a_prefactor * 0.529);
            prefactor[pair] =
                v_prefactor * static_cast<double>(Z_u * Z_v);
            cutoff[pair] = covalent_radii[Z_u] + covalent_radii[Z_v];
        }
    }
    pair_inverse_a = toKokkosView("zbl_pair_inverse_a", inverse_a);
    pair_prefactor = toKokkosView("zbl_pair_prefactor", prefactor);
    pair_cutoff = toKokkosView("zbl_pair_cutoff", cutoff);
    host_pair_inverse_a = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), pair_inverse_a);
    host_pair_prefactor = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), pair_prefactor);
    host_pair_cutoff = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), pair_cutoff);
}

KOKKOS_FUNCTION
double ZBLKokkos::compute(const int Z_u, const int Z_v, const double r) const
{
    return compute_value_gradient(Z_u, Z_v, r).value;
}

KOKKOS_FUNCTION
double ZBLKokkos::compute_gradient(const int Z_u, const int Z_v, const double r) const
{
    return compute_value_gradient(Z_u, Z_v, r).gradient;
}

KOKKOS_FUNCTION
ZBLKokkos::ValueGradient ZBLKokkos::compute_value_gradient(
    const int Z_u, const int Z_v, const double r) const
{
    const std::size_t pair = static_cast<std::size_t>(Z_u)*pair_dimension + Z_v;
    double inverse_a;
    double bare_prefactor;
    double r_max;
    KOKKOS_IF_ON_DEVICE((
        inverse_a = pair_inverse_a(pair);
        bare_prefactor = pair_prefactor(pair);
        r_max = pair_cutoff(pair);
    ))
    KOKKOS_IF_ON_HOST((
        inverse_a = host_pair_inverse_a(pair);
        bare_prefactor = host_pair_prefactor(pair);
        r_max = host_pair_cutoff(pair);
    ))
    if (r >= r_max)
        return {0.0, 0.0};

    const double r_over_a = r*inverse_a;
    const double e_0 = c_0*std::exp(c_exps_0*r_over_a);
    const double e_1 = c_1*std::exp(c_exps_1*r_over_a);
    const double e_2 = c_2*std::exp(c_exps_2*r_over_a);
    const double e_3 = c_3*std::exp(c_exps_3*r_over_a);
    const double phi = e_0 + e_1 + e_2 + e_3;
    const double d_phi__d_r = inverse_a * (
        c_exps_0*e_0 + c_exps_1*e_1 + c_exps_2*e_2 + c_exps_3*e_3);
    const double inverse_r = 1.0/r;
    const double bare_value = bare_prefactor*inverse_r*phi;
    const double bare_gradient = bare_prefactor*inverse_r*inverse_r
        * (r*d_phi__d_r - phi);

    const double x = r/r_max;
    const double x_p_minus_1 = std::pow(x, p - 1);
    const double x_p = x_p_minus_1*x;
    const double x_p_plus_1 = x_p*x;
    const double x_p_plus_2 = x_p_plus_1*x;
    const double envelope = 1.0 - envelope_coefficient_0*x_p
        + envelope_coefficient_1*x_p_plus_1
        - envelope_coefficient_2*x_p_plus_2;
    const double envelope_gradient = (
        - envelope_coefficient_0*p*x_p_minus_1
        + envelope_coefficient_1*(p + 1.0)*x_p
        - envelope_coefficient_2*(p + 2.0)*x_p_plus_1) / r_max;
    return {
        0.5*bare_value*envelope,
        0.5*(bare_value*envelope_gradient + bare_gradient*envelope)};
}

KOKKOS_FUNCTION
ZBLKokkos::ValueGradientF32 ZBLKokkos::compute_value_gradient_f32(
    const int Z_u, const int Z_v, const float r) const
{
    const std::size_t pair = static_cast<std::size_t>(Z_u)*pair_dimension + Z_v;
    float r_max;
    KOKKOS_IF_ON_DEVICE((
        r_max = static_cast<float>(pair_cutoff(pair));
    ))
    KOKKOS_IF_ON_HOST((
        r_max = static_cast<float>(host_pair_cutoff(pair));
    ))
    if (r >= r_max)
        return {0.0f, 0.0f};
    float inverse_a;
    float bare_prefactor;
    KOKKOS_IF_ON_DEVICE((
        inverse_a = static_cast<float>(pair_inverse_a(pair));
        bare_prefactor = static_cast<float>(pair_prefactor(pair));
    ))
    KOKKOS_IF_ON_HOST((
        inverse_a = static_cast<float>(host_pair_inverse_a(pair));
        bare_prefactor = static_cast<float>(host_pair_prefactor(pair));
    ))

    const float c_0f = static_cast<float>(c_0);
    const float c_1f = static_cast<float>(c_1);
    const float c_2f = static_cast<float>(c_2);
    const float c_3f = static_cast<float>(c_3);
    const float c_exps_0f = static_cast<float>(c_exps_0);
    const float c_exps_1f = static_cast<float>(c_exps_1);
    const float c_exps_2f = static_cast<float>(c_exps_2);
    const float c_exps_3f = static_cast<float>(c_exps_3);
    const float envelope_coefficient_0f = static_cast<float>(envelope_coefficient_0);
    const float envelope_coefficient_1f = static_cast<float>(envelope_coefficient_1);
    const float envelope_coefficient_2f = static_cast<float>(envelope_coefficient_2);
    const float p_f = static_cast<float>(p);
    const float r_over_a = r*inverse_a;
    const float e_0 = c_0f*Kokkos::exp(c_exps_0f*r_over_a);
    const float e_1 = c_1f*Kokkos::exp(c_exps_1f*r_over_a);
    const float e_2 = c_2f*Kokkos::exp(c_exps_2f*r_over_a);
    const float e_3 = c_3f*Kokkos::exp(c_exps_3f*r_over_a);
    const float phi = (e_0 + e_1) + (e_2 + e_3);
    const float d_phi__d_r = inverse_a*(
        (c_exps_0f*e_0 + c_exps_1f*e_1)
            + (c_exps_2f*e_2 + c_exps_3f*e_3));
    const float inverse_r = 1.0f/r;
    const float bare_value = bare_prefactor*inverse_r*phi;
    const float bare_gradient = bare_prefactor*inverse_r*inverse_r
        *(r*d_phi__d_r - phi);
    const float x = r/r_max;
    const float x_p_minus_1 = Kokkos::pow(x, p_f - 1.0f);
    const float x_p = x_p_minus_1*x;
    const float x_p_plus_1 = x_p*x;
    const float x_p_plus_2 = x_p_plus_1*x;
    const float envelope = 1.0f - envelope_coefficient_0f*x_p
        + envelope_coefficient_1f*x_p_plus_1
        - envelope_coefficient_2f*x_p_plus_2;
    const float envelope_gradient = (
        - envelope_coefficient_0f*p_f*x_p_minus_1
        + envelope_coefficient_1f*(p_f + 1.0f)*x_p
        - envelope_coefficient_2f*(p_f + 2.0f)*x_p_plus_1)/r_max;
    return {
        0.5f*bare_value*envelope,
        0.5f*(bare_value*envelope_gradient + bare_gradient*envelope)};
}

KOKKOS_FUNCTION
double ZBLKokkos::compute_envelope(const double r, const double r_max, const int p) const
{
    if (r >= r_max) {
        return 0.0;
    }
    double r_over_r_max = r / r_max;
    double v = (1.0 - ((p + 1.0) * (p + 2.0) / 2.0) * std::pow(r_over_r_max, p)
                    + p * (p + 2.0) * std::pow(r_over_r_max, p + 1)
                    - (p * (p + 1.0) / 2.0) * std::pow(r_over_r_max, p + 2));
    return v;
}

KOKKOS_FUNCTION
double ZBLKokkos::compute_envelope_gradient(const double r, const double r_max, const int p) const
{
    if (r >= r_max) {
        return 0.0;
    }
    double r_over_r_max = r / r_max;
    double v = (- ((p + 1.0) * (p + 2.0) / 2.0) * p * std::pow(r_over_r_max, p - 1)
                + p * (p + 2.0) * (p + 1.0) * std::pow(r_over_r_max, p)
                - (p * (p + 1.0) / 2.0) * (p + 2.0) * std::pow(r_over_r_max, p + 1));
    v /= r_max;
    return v;
}

void ZBLKokkos::compute_ZBL(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const int*> atomic_numbers,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> xyz,
    Kokkos::View<double*> node_energies,
    Kokkos::View<double*> node_forces)
{
    Kokkos::View<int*> first_neigh("first_neigh", num_nodes);
    Kokkos::parallel_scan("first_neigh",
        num_nodes,
        KOKKOS_LAMBDA (const int i, int& update, const bool final) {
            const int num_neigh_i = num_neigh(i);
            if (final)
                first_neigh(i) = update;
            update += num_neigh_i;
        });
    Kokkos::fence();

    Kokkos::parallel_for("ZBLKokkos::compute_ZBL",
        Kokkos::TeamPolicy<>(num_nodes, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank();
            const int i0 = first_neigh(i);
            const int type_i = node_types(i);
            const int Z_i = atomic_numbers(type_i);
            double e_i;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_neigh(i)),
                [&] (const int j, double& e_i) {
                    const int ij = i0 + j;
                    const int type_j = neigh_types(ij);
                    const int Z_j = atomic_numbers(type_j);
                    const auto result = compute_value_gradient(
                        Z_i, Z_j, r(ij));
                    e_i += result.value;
                    node_forces(3*ij)   -= xyz(3*ij)   / r(ij) * result.gradient;
                    node_forces(3*ij+1) -= xyz(3*ij+1) / r(ij) * result.gradient;
                    node_forces(3*ij+2) -= xyz(3*ij+2) / r(ij) * result.gradient;
                }, e_i);
            Kokkos::single(Kokkos::PerTeam(team_member), [&]() {
                node_energies(i) += e_i;
            });
        });
}

void ZBLKokkos::compute_ZBL(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const int*> atomic_numbers,
    Kokkos::View<const int*> first_neigh,
    Kokkos::View<const double*> r,
    Kokkos::View<const double*> xyz,
    Kokkos::View<double*> node_energies,
    Kokkos::View<double*> node_forces,
    const int workspace_edge_begin,
    Kokkos::View<const double*> node_weights,
    Kokkos::View<const double*> edge_weights)
{
    Kokkos::parallel_for(
        "ZBLKokkos::compute_ZBL_prepared",
        Kokkos::TeamPolicy<>(execution_space, num_nodes, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank();
            const int i0 = first_neigh(i);
            const int Z_i = atomic_numbers(node_types(i));
            const double node_weight = node_weights.data() == nullptr
                ? 1.0 : node_weights(i);
            double e_i;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_neigh(i)),
                [&] (const int j, double& local_energy) {
                    const int edge = i0+j;
                    const int workspace_edge = edge-workspace_edge_begin;
                    const int Z_j = atomic_numbers(neigh_types(edge));
                    const auto result = compute_value_gradient(
                        Z_i, Z_j, r(edge));
                    const double edge_weight = edge_weights.data() == nullptr
                        ? 1.0 : edge_weights(edge);
                    local_energy += edge_weight*result.value;
                    const double force_weight = node_weight*edge_weight;
                    node_forces(3*workspace_edge) -=
                        force_weight*xyz(3*edge)/r(edge)*result.gradient;
                    node_forces(3*workspace_edge+1) -=
                        force_weight*xyz(3*edge+1)/r(edge)*result.gradient;
                    node_forces(3*workspace_edge+2) -=
                        force_weight*xyz(3*edge+2)/r(edge)*result.gradient;
                }, e_i);
            Kokkos::single(Kokkos::PerTeam(team_member), [&] () {
                node_energies(i) += e_i;
            });
        });
}

#if defined(KOKKOS_ENABLE_CUDA)
namespace {
constexpr int zbl_compact_rows_per_block = 4;
constexpr int zbl_compact_block_threads = 32 * zbl_compact_rows_per_block;

__global__ void zbl_prepared_compact_warp_kernel(
    const ZBLKokkos zbl,
    const int num_nodes,
    const int* __restrict__ node_types,
    const int* __restrict__ num_neigh,
    const int* __restrict__ neigh_types,
    const int* __restrict__ atomic_numbers,
    const int* __restrict__ first_neigh,
    const double* __restrict__ r,
    const float* __restrict__ unit_direction,
    double* __restrict__ node_energies,
    double* __restrict__ node_forces,
    const int workspace_edge_begin,
    const double* __restrict__ node_weights,
    const double* __restrict__ edge_weights,
    const double energy_scale)
{
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    double energy = 0.0;
    if (i < num_nodes) {
        const int i0 = first_neigh[i];
        const int count = num_neigh[i];
        const int Z_i = atomic_numbers[node_types[i]];
        const double node_weight =
            node_weights == nullptr ? 1.0 : node_weights[i];
        for (int j = lane; j < count; j += 32) {
            const int edge = i0 + j;
            const int Z_j = atomic_numbers[neigh_types[edge]];
            const auto result = zbl.compute_value_gradient_f32(
                Z_i, Z_j, static_cast<float>(r[edge]));
            if (result.value == 0.0f && result.gradient == 0.0f)
                continue;
            const double edge_weight =
                edge_weights == nullptr ? 1.0 : edge_weights[edge];
            energy += edge_weight * static_cast<double>(result.value);
            const double force_weight = energy_scale * node_weight * edge_weight;
            const double fg = force_weight * static_cast<double>(result.gradient);
            if (fg != 0.0) {
                const int workspace_edge = edge - workspace_edge_begin;
                node_forces[3 * workspace_edge] -=
                    fg * static_cast<double>(unit_direction[3 * edge]);
                node_forces[3 * workspace_edge + 1] -=
                    fg * static_cast<double>(unit_direction[3 * edge + 1]);
                node_forces[3 * workspace_edge + 2] -=
                    fg * static_cast<double>(unit_direction[3 * edge + 2]);
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        energy += __shfl_xor_sync(0xffffffffu, energy, offset);
    if (i < num_nodes && lane == 0)
        node_energies[i] += energy_scale * energy;
}
} // namespace
#endif

void ZBLKokkos::compute_ZBL(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const int*> atomic_numbers,
    Kokkos::View<const int*> first_neigh,
    Kokkos::View<const double*> r,
    Kokkos::View<const float*> unit_direction,
    Kokkos::View<double*> node_energies,
    Kokkos::View<double*> node_forces,
    const int workspace_edge_begin,
    Kokkos::View<const double*> node_weights,
    Kokkos::View<const double*> edge_weights,
    const double energy_scale)
{
#if defined(KOKKOS_ENABLE_CUDA)
    if (num_nodes <= 0)
        return;
    const int blocks =
        (num_nodes + zbl_compact_rows_per_block - 1) / zbl_compact_rows_per_block;
    zbl_prepared_compact_warp_kernel<<<blocks, zbl_compact_block_threads, 0,
        execution_space.cuda_stream()>>>(
        *this, num_nodes, node_types.data(), num_neigh.data(),
        neigh_types.data(), atomic_numbers.data(), first_neigh.data(),
        r.data(), unit_direction.data(), node_energies.data(),
        node_forces.data(), workspace_edge_begin, node_weights.data(),
        edge_weights.data(), energy_scale);
    return;
#endif
    Kokkos::parallel_for(
        "ZBLKokkos::compute_ZBL_prepared_compact",
        Kokkos::TeamPolicy<>(execution_space, num_nodes, Kokkos::AUTO),
        KOKKOS_CLASS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const int i = team_member.league_rank();
            const int i0 = first_neigh(i);
            const int Z_i = atomic_numbers(node_types(i));
            const double node_weight = node_weights.data() == nullptr
                ? 1.0 : node_weights(i);
            double e_i;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team_member, num_neigh(i)),
                [&] (const int j, double& local_energy) {
                    const int edge = i0+j;
                    const int workspace_edge = edge-workspace_edge_begin;
                    const int Z_j = atomic_numbers(neigh_types(edge));
                    const auto result = compute_value_gradient(
                        Z_i, Z_j, r(edge));
                    const double edge_weight = edge_weights.data() == nullptr
                        ? 1.0 : edge_weights(edge);
                    local_energy += edge_weight*result.value;
                    const double force_weight =
                        energy_scale*node_weight*edge_weight;
                    node_forces(3*workspace_edge) -=
                        force_weight*unit_direction(3*edge)*result.gradient;
                    node_forces(3*workspace_edge+1) -=
                        force_weight*unit_direction(3*edge+1)*result.gradient;
                    node_forces(3*workspace_edge+2) -=
                        force_weight*unit_direction(3*edge+2)*result.gradient;
                }, e_i);
            Kokkos::single(Kokkos::PerTeam(team_member), [&] () {
                node_energies(i) += energy_scale*e_i;
            });
        });
}

namespace {

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)

// Upstream k_zbl's launch geometry: one 32-lane warp per receiver row, four
// warps per 128-thread block, zero dynamic shared memory. Each lane walks
// the row's compact edges lane-strided, so every edge's directed force is
// written by its own lane with no cross-lane traffic, and the row's energy
// partial is reduced in a fixed lane order. A row's result depends only on
// that row's edge range, never on which rows share the launch, so the tiled
// walk (one launch per tile) and the untiled walk agree bitwise.
constexpr int zbl_foundation_rows_per_block = 4;
constexpr int zbl_foundation_block_threads =
    32*zbl_foundation_rows_per_block;

#if defined(KOKKOS_ENABLE_HIP) && defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
__device__ __forceinline__ double zbl_fast_f32_to_f64(const float f)
{
    const unsigned int u = __float_as_uint(f);
    const unsigned long long sign = static_cast<unsigned long long>(u >> 31) << 63;
    const unsigned int exp = (u >> 23) & 0xffu;
    const unsigned int frac = u & 0x7fffffu;
    unsigned long long out;
    if (exp == 0xffu) {
        out = sign | (0x7ffull << 52)
            | (frac ? ((1ull << 51) | (static_cast<unsigned long long>(frac) << 29)) : 0ull);
    } else if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            const int lz = __clz(frac) - 8;
            const unsigned long long d_exp = static_cast<unsigned long long>(897 - lz);
            const unsigned long long d_frac =
                static_cast<unsigned long long>((frac << lz) & 0x7fffffu) << 29;
            out = sign | (d_exp << 52) | d_frac;
        }
    } else {
        out = sign | (static_cast<unsigned long long>(exp + 896u) << 52)
            | (static_cast<unsigned long long>(frac) << 29);
    }
    return __longlong_as_double(static_cast<long long>(out));
}
#endif

template <typename Precision, bool Weighted>
__global__ void zbl_foundation_warp_kernel(
    const ZBLKokkos zbl,
    const int* row_to_node,
    const int* node_types,
    // Source types are indexed by feature node: a source may be a ghost
    // beyond the receivers on both unweighted and weighted tiled graphs.
    const int* source_types,
    const int* atomic_numbers,
    const int* receiver_offsets,
    const int* neigh_indices,
    const Precision* geometry,
    const double* edge_weights,
    const double* node_weights,
    Precision* directed_forces,
    double* node_energies,
    const int num_rows,
    const bool zbl_enabled)
{
    const int row = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
#if defined(KOKKOS_ENABLE_HIP) && defined(SYMMETRIX_HIP_SOFTFLOAT_F64)
    if constexpr (std::is_same_v<Precision, float> && !Weighted) {
        int node = 0;
        float energy_f32 = 0.0f;
        if (row < num_rows) {
            node = row_to_node[row];
            const int Z_receiver = atomic_numbers[node_types[node]];
            const int begin = receiver_offsets[row];
            const int end = receiver_offsets[row+1];
            for (int edge=begin+lane; edge<end; edge+=32) {
                float force = 0.0f;
                if (zbl_enabled) {
                    const int source = neigh_indices[edge];
                    const int Z_source = atomic_numbers[source_types[source]];
                    const float distance = geometry[4*edge+3];
                    const auto result = zbl.compute_value_gradient_f32(
                        Z_receiver, Z_source, distance);
                    energy_f32 += result.value;
                    force = -result.gradient;
                }
                directed_forces[3*edge] = force*geometry[4*edge];
                directed_forces[3*edge+1] = force*geometry[4*edge+1];
                directed_forces[3*edge+2] = force*geometry[4*edge+2];
            }
        }
        for (int offset=16; offset>0; offset>>=1)
            energy_f32 += __shfl_xor(energy_f32, offset, 32);
        if (row < num_rows && lane == 0)
            node_energies[node] = zbl_fast_f32_to_f64(energy_f32);
        return;
    }
#endif
    int node = 0;
    double energy = 0.0;
    if (row < num_rows) {
        node = row_to_node[row];
        const int Z_receiver = atomic_numbers[node_types[node]];
        // Whole-module rule: the ZBL energy takes the edge weight only;
        // the force takes node weight times edge weight.
        double node_weight = 1.0;
        if constexpr (Weighted)
            node_weight = node_weights[row];
        const int begin = receiver_offsets[row];
        const int end = receiver_offsets[row+1];
        for (int edge=begin+lane; edge<end; edge+=32) {
            Precision force = 0;
            if (zbl_enabled) {
                const int source = neigh_indices[edge];
                const int Z_source = atomic_numbers[source_types[source]];
                // The distance is read before the precision branch to keep
                // the load order the Kokkos body relies on.
                const Precision distance = geometry[4*edge+3];
                if constexpr (std::is_same_v<Precision, float>) {
                    const auto result = zbl.compute_value_gradient_f32(
                        Z_receiver, Z_source, distance);
                    if constexpr (Weighted) {
                        const double edge_weight = edge_weights[edge];
                        energy += edge_weight
                            *static_cast<double>(result.value);
                        force = -result.gradient
                            *static_cast<float>(node_weight*edge_weight);
                    } else {
                        energy += static_cast<double>(result.value);
                        force = -result.gradient;
                    }
                } else {
                    const auto result = zbl.compute_value_gradient(
                        Z_receiver, Z_source,
                        static_cast<double>(distance));
                    if constexpr (Weighted) {
                        const double edge_weight = edge_weights[edge];
                        energy += edge_weight*result.value;
                        force = static_cast<Precision>(
                            -result.gradient*node_weight*edge_weight);
                    } else {
                        energy += result.value;
                        force = static_cast<Precision>(-result.gradient);
                    }
                }
            }
            directed_forces[3*edge] = force*geometry[4*edge];
            directed_forces[3*edge+1] = force*geometry[4*edge+1];
            directed_forces[3*edge+2] = force*geometry[4*edge+2];
        }
    }
#if defined(KOKKOS_ENABLE_CUDA)
    // Upstream k_zbl's warp_sum: a fixed butterfly that leaves the row total
    // on every lane. No lane leaves before the shuffle, so the full-lane
    // mask stays valid in the last partial block.
    for (int offset=16; offset>0; offset>>=1)
        energy += __shfl_xor_sync(0xffffffffu, energy, offset);
    if (row < num_rows && lane == 0)
        node_energies[node] = energy;
#else
    // HIP wavefronts are 32 or 64 lanes, so the row reduction stages the
    // lane partials in shared memory instead of relying on warp-intrinsic
    // width semantics; every thread reaches the barrier, which keeps the
    // last partial block divergence-free. Lane 0 sums the row's slots in
    // lane order.
    __shared__ double lane_partials[zbl_foundation_block_threads];
    lane_partials[threadIdx.x] = energy;
    __syncthreads();
    if (row < num_rows && lane == 0) {
        double total = 0.0;
        for (int offset=0; offset<32; ++offset)
            total += lane_partials[(threadIdx.x & ~31)+offset];
        node_energies[node] = total;
    }
#endif
}

// Raw-launch dispatch for the accelerator default execution spaces. Returns
// whether the route handled the call; every other space (Serial, OpenMP)
// keeps the Kokkos RangePolicy body, where one thread per row is already
// the right shape and thread reductions would only add overhead.
template <typename ExecutionSpace, typename Precision, bool Weighted>
bool zbl_foundation_launch_warp(
    const ExecutionSpace& execution_space,
    const ZBLKokkos& zbl,
    const int num_rows,
    const int* row_to_node,
    const int* node_types,
    const int* source_types,
    const int* atomic_numbers,
    const int* receiver_offsets,
    const int* neigh_indices,
    const Precision* geometry,
    const double* edge_weights,
    const double* node_weights,
    Precision* directed_forces,
    double* node_energies,
    const bool zbl_enabled)
{
    if (num_rows <= 0)
        return true;
    const unsigned blocks = (static_cast<unsigned>(num_rows)
        +zbl_foundation_rows_per_block-1)/zbl_foundation_rows_per_block;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>) {
        zbl_foundation_warp_kernel<Precision, Weighted><<<
            blocks, zbl_foundation_block_threads, 0,
            execution_space.cuda_stream()>>>(
            zbl, row_to_node, node_types, source_types, atomic_numbers,
            receiver_offsets, neigh_indices, geometry, edge_weights,
            node_weights, directed_forces, node_energies, num_rows,
            zbl_enabled);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(
                "ZBLKokkos foundation warp CUDA launch failed: "
                +std::string(cudaGetErrorString(status)));
        return true;
    }
#endif
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>) {
        zbl_foundation_warp_kernel<Precision, Weighted><<<
            blocks, zbl_foundation_block_threads, 0,
            execution_space.hip_stream()>>>(
            zbl, row_to_node, node_types, source_types, atomic_numbers,
            receiver_offsets, neigh_indices, geometry, edge_weights,
            node_weights, directed_forces, node_energies, num_rows,
            zbl_enabled);
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess)
            throw std::runtime_error(
                "ZBLKokkos foundation warp HIP launch failed: "
                +std::string(hipGetErrorString(status)));
        return true;
    }
#endif
    return false;
}

#endif  // KOKKOS_ENABLE_CUDA || KOKKOS_ENABLE_HIP

}  // namespace

template <typename Precision>
void ZBLKokkos::compute_ZBL_foundation(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_rows,
    Kokkos::View<const int*> row_to_node,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> source_types,
    Kokkos::View<const int*> atomic_numbers,
    Kokkos::View<const int*> receiver_offsets,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const Precision*> geometry,
    Kokkos::View<Precision*> directed_forces,
    Kokkos::View<double*> node_energies,
    const bool zbl_enabled)
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (zbl_foundation_launch_warp<Kokkos::DefaultExecutionSpace, Precision,
            false>(
        execution_space, *this, num_rows, row_to_node.data(),
        node_types.data(), source_types.data(), atomic_numbers.data(),
        receiver_offsets.data(), neigh_indices.data(), geometry.data(),
        nullptr, nullptr, directed_forces.data(), node_energies.data(),
        zbl_enabled))
        return;
#endif
    Kokkos::parallel_for(
        "ZBLKokkos::compute_ZBL_foundation",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num_rows),
        KOKKOS_CLASS_LAMBDA (const int row) {
            const int node = row_to_node(row);
            const int Z_receiver = atomic_numbers(node_types(node));
            double energy = 0.0;
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row+1);
            for (int edge=begin; edge<end; ++edge) {
                Precision force = 0;
                if (zbl_enabled) {
                    const int source = neigh_indices(edge);
                    const int Z_source = atomic_numbers(source_types(source));
                    // nvcc: an extended __host__ __device__ lambda cannot
                    // first-capture a view inside a constexpr-if branch, so
                    // the distance is read before the branch.
                    const Precision distance = geometry(4*edge+3);
                    if constexpr (std::is_same_v<Precision,float>) {
                        const auto result = compute_value_gradient_f32(
                            Z_receiver, Z_source, distance);
                        energy += static_cast<double>(result.value);
                        force = -result.gradient;
                    } else {
                        const auto result = compute_value_gradient(
                            Z_receiver, Z_source,
                            static_cast<double>(distance));
                        energy += result.value;
                        force = static_cast<Precision>(-result.gradient);
                    }
                }
                directed_forces(3*edge) = force*geometry(4*edge);
                directed_forces(3*edge+1) = force*geometry(4*edge+1);
                directed_forces(3*edge+2) = force*geometry(4*edge+2);
            }
            node_energies(node) = energy;
        });
}

template <typename Precision>
void ZBLKokkos::compute_ZBL_foundation_weighted(
    const Kokkos::DefaultExecutionSpace& execution_space,
    const int num_rows,
    Kokkos::View<const int*> row_to_node,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> source_types,
    Kokkos::View<const int*> atomic_numbers,
    Kokkos::View<const int*> receiver_offsets,
    Kokkos::View<const int*> neigh_indices,
    Kokkos::View<const Precision*> geometry,
    Kokkos::View<const double*> edge_weights,
    Kokkos::View<const double*> node_weights,
    Kokkos::View<Precision*> directed_forces,
    Kokkos::View<double*> node_energies,
    const bool zbl_enabled)
{
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if (zbl_foundation_launch_warp<Kokkos::DefaultExecutionSpace, Precision,
            true>(
        execution_space, *this, num_rows, row_to_node.data(),
        node_types.data(), source_types.data(), atomic_numbers.data(),
        receiver_offsets.data(), neigh_indices.data(), geometry.data(),
        edge_weights.data(), node_weights.data(), directed_forces.data(),
        node_energies.data(), zbl_enabled))
        return;
#endif
    Kokkos::parallel_for(
        "ZBLKokkos::compute_ZBL_foundation_weighted",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(
            execution_space, 0, num_rows),
        KOKKOS_CLASS_LAMBDA (const int row) {
            const int node = row_to_node(row);
            const int Z_receiver = atomic_numbers(node_types(node));
            // Whole-module rule: the ZBL energy takes the edge weight only;
            // the force takes node weight times edge weight.
            const double node_weight = node_weights(row);
            double energy = 0.0;
            const int begin = receiver_offsets(row);
            const int end = receiver_offsets(row+1);
            for (int edge=begin; edge<end; ++edge) {
                Precision force = 0;
                if (zbl_enabled) {
                    const int source = neigh_indices(edge);
                    const int Z_source = atomic_numbers(source_types(source));
                    const double edge_weight = edge_weights(edge);
                    // nvcc: an extended __host__ __device__ lambda cannot
                    // first-capture a view inside a constexpr-if branch, so
                    // the distance is read before the branch.
                    const Precision distance = geometry(4*edge+3);
                    if constexpr (std::is_same_v<Precision,float>) {
                        const auto result = compute_value_gradient_f32(
                            Z_receiver, Z_source, distance);
                        energy += edge_weight
                            *static_cast<double>(result.value);
                        force = -result.gradient
                            *static_cast<float>(node_weight*edge_weight);
                    } else {
                        const auto result = compute_value_gradient(
                            Z_receiver, Z_source,
                            static_cast<double>(distance));
                        energy += edge_weight*result.value;
                        force = static_cast<Precision>(
                            -result.gradient*node_weight*edge_weight);
                    }
                }
                directed_forces(3*edge) = force*geometry(4*edge);
                directed_forces(3*edge+1) = force*geometry(4*edge+1);
                directed_forces(3*edge+2) = force*geometry(4*edge+2);
            }
            node_energies(node) = energy;
        });
}

// The staged MH0 evaluator is built twice; keep its ZBL legs beside it.
template void ZBLKokkos::compute_ZBL_foundation<float>(
    const Kokkos::DefaultExecutionSpace&, int,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const float*>, Kokkos::View<float*>,
    Kokkos::View<double*>, bool);
template void ZBLKokkos::compute_ZBL_foundation<double>(
    const Kokkos::DefaultExecutionSpace&, int,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const double*>, Kokkos::View<double*>,
    Kokkos::View<double*>, bool);
template void ZBLKokkos::compute_ZBL_foundation_weighted<float>(
    const Kokkos::DefaultExecutionSpace&, int,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const float*>, Kokkos::View<const double*>,
    Kokkos::View<const double*>, Kokkos::View<float*>,
    Kokkos::View<double*>, bool);
template void ZBLKokkos::compute_ZBL_foundation_weighted<double>(
    const Kokkos::DefaultExecutionSpace&, int,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const int*>, Kokkos::View<const int*>,
    Kokkos::View<const double*>, Kokkos::View<const double*>,
    Kokkos::View<const double*>, Kokkos::View<double*>,
    Kokkos::View<double*>, bool);
