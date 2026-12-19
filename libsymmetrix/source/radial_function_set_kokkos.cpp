#include <vector>
#include <cmath>
#include <cstddef>
#include <utility>

#include "radial_function_set_kokkos.hpp"

template <typename Precision>
RadialFunctionSetKokkos<Precision>::RadialFunctionSetKokkos()
{
}

template <typename Precision>
RadialFunctionSetKokkos<Precision>::RadialFunctionSetKokkos(
    double h,
    const std::vector<std::vector<std::vector<double>>>& node_values,
    const std::vector<std::vector<std::vector<double>>>& node_derivatives,
    double x0,
    double cutoff)
{
    // TODO: sanitize input
    this->h = h;
    this->x0 = x0;
    num_edge_types = node_values.size();
    num_functions = node_values[0].size();
    num_nodes = node_values[0][0].size();
    this->cutoff = std::isfinite(cutoff)
        ? cutoff : x0+h*(num_nodes-1);

    auto c = Kokkos::View<Precision****, Kokkos::LayoutRight>(
        "coefficients", num_edge_types, num_nodes-1, 4, num_functions);
    auto h_c = Kokkos::create_mirror_view(c);
    const std::size_t pair_size =
        static_cast<std::size_t>(num_nodes-1)*4*num_functions;
    for (int a=0; a<num_edge_types; ++a)
        fit_pair_coefficients(
            h_c.data()+a*pair_size,h,node_values[a],node_derivatives[a]);
    Kokkos::deep_copy(c, h_c);
    coefficients = c;
}

template <typename Precision>
RadialFunctionSetKokkos<Precision>::RadialFunctionSetKokkos(
    double h,
    Kokkos::View<const Precision****,Kokkos::LayoutRight> coefficients,
    double x0, double cutoff)
    : h(h), x0(x0), cutoff(cutoff),
      num_edge_types(coefficients.extent_int(0)),
      num_functions(coefficients.extent_int(3)),
      num_nodes(coefficients.extent_int(1)+1),
      coefficients(std::move(coefficients))
{
}

template <typename Precision>
void RadialFunctionSetKokkos<Precision>::fit_pair_coefficients(
    Precision* output, double h,
    const std::vector<std::vector<double>>& node_values,
    const std::vector<std::vector<double>>& node_derivatives)
{
    const int functions = node_values.size();
    const int nodes = node_values[0].size();
    for (int i=0; i<nodes-1; ++i) {
        auto* row = output+static_cast<std::size_t>(i)*4*functions;
        for (int j=0; j<functions; ++j) {
            row[j] = static_cast<Precision>(node_values[j][i]);
            row[functions+j] = static_cast<Precision>(node_derivatives[j][i]);
            row[2*functions+j] = static_cast<Precision>(
                (-3*node_values[j][i] -2*h*node_derivatives[j][i]
                    + 3*node_values[j][i+1] - h*node_derivatives[j][i+1]) / (h*h));
            row[3*functions+j] = static_cast<Precision>(
                (2*node_values[j][i] + h*node_derivatives[j][i]
                    - 2*node_values[j][i+1] + h*node_derivatives[j][i+1]) / (h*h*h));
        }
    }
}


template <typename Precision>
void RadialFunctionSetKokkos<Precision>::evaluate(
    const int num_nodes,
    Kokkos::View<const int*> node_types,
    Kokkos::View<const int*> num_neigh,
    Kokkos::View<const int*> neigh_types,
    Kokkos::View<const int*> type_to_active,
    int num_active_types,
    Kokkos::View<const double*> r,
    Kokkos::View<Precision**,Kokkos::LayoutRight> R,
    Kokkos::View<Precision**,Kokkos::LayoutRight> R_deriv,
    const bool evaluate_derivatives) const
{
    const auto h = this->h;
    const auto x0 = this->x0;
    const auto num_functions = this->num_functions;
    const auto num_intervals = this->num_nodes-1;
    const auto c = this->coefficients;

    // TODO: shouldn't need all this
    // Build i_list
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
    Kokkos::View<int*> i_list("i_list", r.size());
    Kokkos::parallel_for("ij lists",
        num_nodes,
        KOKKOS_LAMBDA (const int i) {
            int ij = first_neigh(i);
            for (int j=0; j<num_neigh(i); ++j) {
                i_list(ij) = i;
                ij += 1;
            }
        });
    Kokkos::fence();

    Kokkos::parallel_for(
        "RadialFunctionSetKokkos::evaluate",
        // TODO: empirically, this vector_length appears to be the best choice,
        //       provided num_functions is sufficiently large, and from what i understand
        //       this parameter is essentially ignored on cpu, making it okay there too.
        //       but it would be nice to have something smarter.
        Kokkos::TeamPolicy<>(r.size(), Kokkos::AUTO, 32),
        KOKKOS_LAMBDA (Kokkos::TeamPolicy<>::member_type team_member) {
            const std::size_t ij = static_cast<std::size_t>(
                team_member.league_rank());
            // determine edge type
            const int type_i = type_to_active(node_types(i_list(ij)));
            const int type_j = type_to_active(neigh_types(ij));
            const int type_ij = (type_i <= type_j)
                ? type_i*(2*num_active_types-type_i-1)/2 + type_j
                : type_j*(2*num_active_types-type_j-1)/2 + type_i;
            // compute x, x^2, x^3
            int n = static_cast<int>(Kokkos::floor((r(ij)-x0)/h));
            double x = r(ij)-x0-h*n;
            if (n < 0) {
                n = 0;
                x = 0.0;
            } else if (n >= num_intervals) {
                n = num_intervals-1;
                x = h;
            }
            const double xx = x*x;
            const double xxx = xx*x;
            const double two_x = 2*x;
            const double three_xx = 3*xx;
            // compute function values
            Kokkos::parallel_for(
                Kokkos::TeamVectorRange(team_member, num_functions),
                [&] (const int k) {
                    const Precision c0 = c(type_ij,n,0,k);
                    const Precision c1 = c(type_ij,n,1,k);
                    const Precision c2 = c(type_ij,n,2,k);
                    const Precision c3 = c(type_ij,n,3,k);
                    R(ij,k) = c0 + c1*static_cast<Precision>(x)
                        + c2*static_cast<Precision>(xx)
                        + c3*static_cast<Precision>(xxx);
                    if (evaluate_derivatives) {
                        R_deriv(ij,k) = c1
                            + c2*static_cast<Precision>(two_x)
                            + c3*static_cast<Precision>(three_xx);
                    }
                });
        });
        Kokkos::fence();
}

template class RadialFunctionSetKokkos<float>;
template class RadialFunctionSetKokkos<double>;
